from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO as StablePPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.utils import explained_variance

from experiments import Baseline_yfinance as baseline


UNCERTAINTY_COLUMNS = (
    "spsa_sensitivity",
    "action_dispersion",
    "action_sign_flip_rate",
)
FEATURE_GROUPS = {
    "momentum": ("macd", "rsi", "cci"),
    "volatility": (
        "realized_vol_20",
        "atr_pct",
        "bollinger_width_20",
        "daily_range_pct",
    ),
    "trend": (
        "sma_distance_20",
        "sma_distance_50",
        "ema_distance_20",
        "ema_distance_50",
        "adx",
    ),
    "trend_volatility": (
        "sma_distance_20",
        "sma_distance_50",
        "ema_distance_20",
        "ema_distance_50",
        "adx",
        "realized_vol_20",
        "atr_pct",
        "bollinger_width_20",
        "daily_range_pct",
    ),
    "trend_overlay": (
        "sma_distance_20",
        "sma_distance_50",
        "ema_distance_20",
        "ema_distance_50",
        "adx",
        "turbulence",
    ),
    "combined": (
        "macd",
        "rsi",
        "cci",
        "adx",
        "realized_vol_20",
        "atr_pct",
        "bollinger_width_20",
        "daily_range_pct",
        "sma_distance_20",
        "sma_distance_50",
        "ema_distance_20",
        "ema_distance_50",
        "turbulence",
    ),
}
INDICATOR_COLUMNS = tuple(dict.fromkeys(
    column for columns in FEATURE_GROUPS.values() for column in columns
))


class FeatureTradingEnv(gym.Env):
    """Long-only daily trading environment with train-fitted observations."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        data: pd.DataFrame,
        feature_columns: tuple[str, ...],
        training_data: pd.DataFrame,
    ) -> None:
        super().__init__()
        self.df = data.sort_values(["datadate", "tic"]).copy()
        self.tickers = list(pd.unique(self.df["tic"]))
        self.stock_dim = len(self.tickers)
        self.feature_columns = feature_columns
        self.initial_balance = float(baseline.INITIAL_BALANCE)
        self.hmax = float(baseline.HMAX_NORMALIZE)
        self.transaction_fee = float(baseline.TRANSACTION_FEE_PERCENT)
        self.day = 0
        self.cash = self.initial_balance
        self.holdings = np.zeros(self.stock_dim, dtype=np.float64)
        self.prices = self._prices_at(0)
        self.asset_memory = [self.initial_balance]
        self.feature_mean: dict[tuple[str, str], float] = {}
        self.feature_std: dict[tuple[str, str], float] = {}
        self.price_scale = {}
        for ticker in self.tickers:
            ticker_train = training_data[training_data["tic"] == ticker]
            price_mean = float(ticker_train["adjcp"].mean())
            self.price_scale[ticker] = max(abs(price_mean), 1e-6)
            for column in self.feature_columns:
                values = ticker_train[column].astype(float)
                mean = float(values.mean())
                std = float(values.std())
                self.feature_mean[(ticker, column)] = mean
                self.feature_std[(ticker, column)] = (
                    std if np.isfinite(std) and std > 1e-8 else 1.0
                )
        self.observation_size = 1 + 2 * self.stock_dim + (
            len(self.feature_columns) * self.stock_dim
        )
        self.action_space = gym.spaces.Box(
            low=-1, high=1, shape=(self.stock_dim,), dtype=np.float32
        )
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.observation_size,), dtype=np.float32
        )

    @property
    def date_count(self) -> int:
        return int(self.df["datadate"].nunique())

    @property
    def data(self) -> pd.DataFrame:
        return self.df[self.df.index == self.day]

    def _prices_at(self, day: int) -> np.ndarray:
        rows = self.df[self.df.index == day].set_index("tic").reindex(self.tickers)
        return rows["adjcp"].to_numpy(dtype=np.float64)

    def _get_observation(self) -> np.ndarray:
        rows = self.data.set_index("tic").reindex(self.tickers)
        values = [
            self.cash / self.initial_balance,
            *(self.prices[i] / self.price_scale[ticker] for i, ticker in enumerate(self.tickers)),
            *(self.holdings / self.hmax),
        ]
        for column in self.feature_columns:
            for ticker in self.tickers:
                standardized = (
                    float(rows.loc[ticker, column]) - self.feature_mean[(ticker, column)]
                ) / self.feature_std[(ticker, column)]
                values.append(float(np.clip(standardized, -10, 10)))
        return np.asarray(values, dtype=np.float32)

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.day = 0
        self.cash = self.initial_balance
        self.holdings = np.zeros(self.stock_dim, dtype=np.float64)
        self.prices = self._prices_at(self.day)
        self.asset_memory = [self.initial_balance]
        return self._get_observation(), {}

    def step(self, action: np.ndarray):
        if self.day >= self.date_count - 1:
            return self._get_observation(), 0.0, True, False, {}

        begin_value = self.cash + float(np.dot(self.prices, self.holdings))
        actions = np.asarray(action, dtype=np.float64).reshape(-1) * self.hmax
        sell_order = np.argsort(actions)
        for index in sell_order:
            if actions[index] < 0:
                shares = min(abs(actions[index]), self.holdings[index])
                self.cash += self.prices[index] * shares * (1 - self.transaction_fee)
                self.holdings[index] -= shares
        for index in np.argsort(actions)[::-1]:
            if actions[index] > 0:
                affordable = self.cash // self.prices[index]
                shares = min(affordable, actions[index])
                cost = self.prices[index] * shares * (1 + self.transaction_fee)
                if cost > self.cash and shares > 0:
                    shares = self.cash / (
                        self.prices[index] * (1 + self.transaction_fee)
                    )
                    cost = self.prices[index] * shares * (1 + self.transaction_fee)
                self.cash -= cost
                self.holdings[index] += shares

        self.day += 1
        self.prices = self._prices_at(self.day)
        end_value = self.cash + float(np.dot(self.prices, self.holdings))
        self.asset_memory.append(end_value)
        reward = (end_value - begin_value) * baseline.REWARD_SCALING
        terminated = self.day >= self.date_count - 1
        return self._get_observation(), reward, terminated, False, {}


class ObservationNoiseWrapper(gym.ObservationWrapper):
    """Apply reproducible Rademacher noise to selected observation indices."""

    def __init__(
        self, env: gym.Env, scales: np.ndarray, noise_size: float
    ) -> None:
        super().__init__(env)
        if noise_size < 0:
            raise ValueError("noise_size must be non-negative")
        if scales.shape != self.observation_space.shape:
            raise ValueError("scales must match the observation shape")
        self.scales = np.asarray(scales, dtype=np.float32)
        self.noise_size = float(noise_size)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        if self.noise_size == 0 or not np.any(self.scales):
            return np.asarray(observation, dtype=np.float32)
        direction = self.np_random.choice(np.array([-1.0, 1.0]), size=self.scales.size)
        return np.asarray(
            observation + self.noise_size * self.scales * direction,
            dtype=np.float32,
        )


class RobustPPO(StablePPO):
    """PPO with an optional paired-observation action-consistency penalty."""

    def __init__(
        self,
        *args: Any,
        consistency_coef: float = 0.0,
        consistency_samples: int = 1,
        consistency_perturbation_size: float = 0.05,
        consistency_scales: list[float] | None = None,
        **kwargs: Any,
    ) -> None:
        if consistency_coef < 0:
            raise ValueError("consistency_coef must be non-negative")
        if consistency_samples < 1:
            raise ValueError("consistency_samples must be positive")
        if consistency_perturbation_size <= 0:
            raise ValueError("consistency_perturbation_size must be positive")
        super().__init__(*args, **kwargs)
        self.consistency_coef = float(consistency_coef)
        self.consistency_samples = int(consistency_samples)
        self.consistency_perturbation_size = float(consistency_perturbation_size)
        self.consistency_scales = consistency_scales

    def train(self) -> None:
        """Run PPO optimization, adding differentiable consistency loss if enabled."""
        if self.consistency_coef == 0:
            return super().train()
        if not isinstance(self.action_space, spaces.Box):
            raise TypeError("Action consistency currently requires a Box action space")
        if self.consistency_scales is None:
            raise ValueError("consistency_scales are required when the penalty is enabled")

        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        clip_range_vf = (
            self.clip_range_vf(self._current_progress_remaining)
            if self.clip_range_vf is not None
            else None
        )
        entropy_losses: list[float] = []
        pg_losses: list[float] = []
        value_losses: list[float] = []
        consistency_losses: list[float] = []
        clip_fractions: list[float] = []
        approx_kl_divs: list[float] = []
        continue_training = True

        for epoch in range(self.n_epochs):
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations, actions
                )
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                ratio = torch.exp(log_prob - rollout_data.old_log_prob)
                policy_loss = -torch.min(
                    advantages * ratio,
                    advantages * torch.clamp(ratio, 1 - clip_range, 1 + clip_range),
                ).mean()
                clip_fractions.append(
                    torch.mean((torch.abs(ratio - 1) > clip_range).float()).item()
                )
                values_pred = values
                if clip_range_vf is not None:
                    values_pred = rollout_data.old_values + torch.clamp(
                        values - rollout_data.old_values,
                        -clip_range_vf,
                        clip_range_vf,
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                entropy_loss = (
                    -torch.mean(-log_prob) if entropy is None else -torch.mean(entropy)
                )

                observation = rollout_data.observations
                scales = torch.as_tensor(
                    self.consistency_scales,
                    dtype=observation.dtype,
                    device=observation.device,
                )
                directions = torch.empty(
                    (self.consistency_samples, *observation.shape),
                    dtype=observation.dtype,
                    device=observation.device,
                ).bernoulli_(0.5).mul_(2).sub_(1)
                directions = directions * scales
                offsets = self.consistency_perturbation_size * directions
                paired = torch.cat((observation.unsqueeze(0) + offsets,
                                    observation.unsqueeze(0) - offsets), dim=0)
                means = self.policy.get_distribution(
                    paired.reshape(-1, observation.shape[-1])
                ).distribution.mean
                means = means.reshape(2, self.consistency_samples, observation.shape[0], -1)
                consistency_loss = F.mse_loss(means[0], means[1])
                loss = (
                    policy_loss
                    + self.ent_coef * entropy_loss
                    + self.vf_coef * value_loss
                    + self.consistency_coef * consistency_loss
                )

                with torch.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = torch.mean(
                        (torch.exp(log_ratio) - 1) - log_ratio
                    ).cpu().numpy()
                    approx_kl_divs.append(float(approx_kl_div))
                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
                pg_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropy_losses.append(float(entropy_loss.item()))
                consistency_losses.append(float(consistency_loss.item()))
            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()
        )
        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/consistency_loss", np.mean(consistency_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", torch.exp(self.policy.log_std).mean().item())
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)


def state_scales(
    observation_size: int,
    ticker_count: int,
    feature_count: int,
    groups: tuple[str, ...] = ("market_features",),
) -> np.ndarray:
    """Build a scale mask for observation groups in the environment schema."""
    known_groups = {"cash", "prices", "holdings", "market_features"}
    unknown = sorted(set(groups) - known_groups)
    if unknown:
        raise ValueError(f"Unknown perturbation state groups: {unknown}")
    expected_size = 1 + 2 * ticker_count + feature_count * ticker_count
    if observation_size != expected_size:
        raise ValueError("observation_size does not match ticker/feature dimensions")
    scales = np.zeros(observation_size, dtype=np.float32)
    if "cash" in groups:
        scales[0] = 1
    if "prices" in groups:
        scales[1:1 + ticker_count] = 1
    if "holdings" in groups:
        start = 1 + ticker_count
        scales[start:start + ticker_count] = 1
    if "market_features" in groups:
        scales[1 + 2 * ticker_count:] = 1
    return scales


def policy_action(model: StablePPO, observation: np.ndarray) -> np.ndarray:
    action, _ = model.predict(observation, deterministic=True)
    return np.asarray(action, dtype=np.float32).reshape(-1)


def estimate_uncertainty(
    model: StablePPO,
    observation: np.ndarray,
    scales: np.ndarray,
    rng: np.random.Generator,
    perturbation_samples: int,
    perturbation_size: float,
) -> tuple[np.ndarray, dict[str, float]]:
    action = policy_action(model, observation)
    gradients = []
    perturbed_actions = []

    for _ in range(perturbation_samples):
        direction = rng.choice(np.array([-1.0, 1.0]), size=observation.size)
        offset = perturbation_size * scales * direction
        plus_action = policy_action(model, observation + offset)
        minus_action = policy_action(model, observation - offset)
        gradients.append(
            np.outer((plus_action - minus_action) / (2 * perturbation_size), direction)
        )
        perturbed_actions.extend((plus_action, minus_action))

    perturbed = np.asarray(perturbed_actions)
    signals = {
        "spsa_sensitivity": float(
            np.mean([np.linalg.norm(gradient) for gradient in gradients])
        ),
        "action_dispersion": float(np.sqrt(np.mean((perturbed - action) ** 2))),
        "action_sign_flip_rate": float(
            np.mean(np.sign(perturbed) != np.sign(action))
        ),
    }
    return action, signals


def split_dates(
    data: pd.DataFrame, train_fraction: float, validation_fraction: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dates = np.array(sorted(pd.to_datetime(data["datadate"].unique())))
    train_end = int(len(dates) * train_fraction)
    validation_end = train_end + int(len(dates) * validation_fraction)
    if (
        train_end < 2
        or validation_end - train_end < 2
        or len(dates) - validation_end < 2
    ):
        raise ValueError(
            "Each chronological split needs at least two dates; adjust the split "
            "fractions or provide more data."
        )

    partitions = []
    for selected_dates in (
        dates[:train_end],
        dates[train_end:validation_end],
        dates[validation_end:],
    ):
        part = data[pd.to_datetime(data["datadate"]).isin(selected_dates)].copy()
        part = part.sort_values(["datadate", "tic"]).reset_index(drop=True)
        part.index = pd.factorize(part["datadate"])[0]
        partitions.append(part)
    return partitions[0], partitions[1], partitions[2]


def max_drawdown(asset_memory: list[float]) -> float:
    values = np.asarray(asset_memory, dtype=float)
    peaks = np.maximum.accumulate(values)
    return float(np.min(values / peaks - 1))


def evaluate(
    model: StablePPO,
    data: pd.DataFrame,
    training_data: pd.DataFrame,
    feature_columns: tuple[str, ...],
    scales: np.ndarray,
    perturbation_samples: int,
    perturbation_size: float,
    seed: int,
    threshold_column: str | None = None,
    threshold: float | None = None,
    action_noise_size: float = 0.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    env = FeatureTradingEnv(data, feature_columns, training_data)
    observation, _ = env.reset()
    rng = np.random.default_rng(seed)
    rows = []
    while env.day < len(env.df.index.unique()) - 1:
        clean_observation = np.asarray(observation, dtype=np.float32)
        action, signals = estimate_uncertainty(
            model,
            clean_observation,
            scales,
            rng,
            perturbation_samples,
            perturbation_size,
        )
        if action_noise_size > 0:
            direction = rng.choice(np.array([-1.0, 1.0]), size=clean_observation.size)
            action_observation = clean_observation + action_noise_size * scales * direction
            action = policy_action(model, action_observation.astype(np.float32))
        intervened = (
            threshold_column is not None
            and threshold is not None
            and signals[threshold_column] > threshold
        )
        applied_action = np.zeros_like(action) if intervened else action
        previous_value = env.asset_memory[-1]
        decision_date = pd.Timestamp(env.data["datadate"].iloc[0]).strftime("%Y-%m-%d")
        observation, _, _, _, _ = env.step(applied_action)
        current_value = env.asset_memory[-1]
        rows.append({
            "step": len(rows),
            "decision_date": decision_date,
            **signals,
            "intervened": intervened,
            "action_noise_size": float(action_noise_size),
            "applied_action_norm": float(np.linalg.norm(applied_action)),
            "portfolio_return": (
                current_value / previous_value - 1
                if previous_value
                else 0.0
            ),
            "asset_value": current_value,
        })

    frame = pd.DataFrame(rows)
    returns = frame["portfolio_return"]
    sharpe = float(baseline.calculate_sharpe(env.asset_memory))
    summary: dict[str, Any] = {
        "steps": len(frame),
        "cumulative_return": float(env.asset_memory[-1] / env.asset_memory[0] - 1),
        "sharpe": sharpe if np.isfinite(sharpe) else None,
        "max_drawdown": max_drawdown(env.asset_memory),
        "intervention_rate": float(frame["intervened"].mean()) if len(frame) else 0.0,
        "mean_daily_return": float(returns.mean()) if len(returns) else 0.0,
    }
    return summary, frame


def rank_auc(scores: pd.Series, adverse: pd.Series) -> float | None:
    positive = adverse.astype(bool)
    positives = int(positive.sum())
    negatives = len(positive) - positives
    if positives == 0 or negatives == 0:
        return None
    ranks = scores.rank(method="average")
    return float(
        (ranks[positive].sum() - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def uncertainty_quality(frame: pd.DataFrame) -> pd.DataFrame:
    adverse = frame["portfolio_return"] < 0
    rows = []
    top_count = max(1, int(np.ceil(len(frame) * 0.1)))
    for column in UNCERTAINTY_COLUMNS:
        top = frame.nlargest(top_count, column)
        rows.append({
            "uncertainty_measure": column,
            "adverse_decision_rate": float(adverse.mean()),
            "adverse_decision_auc": rank_auc(frame[column], adverse),
            "adverse_rate_top_10pct": float(
                (top["portfolio_return"] < 0).mean()
            ),
            "mean_return_top_10pct": float(top["portfolio_return"].mean()),
        })
    return pd.DataFrame(rows)


def finite_metrics(prefix: str, values: dict[str, Any]) -> dict[str, float]:
    metrics = {}
    for key, value in values.items():
        if isinstance(value, (int, float, np.number)) and np.isfinite(value):
            metrics[f"{prefix}_{key}"] = float(value)
    return metrics


def run(args: argparse.Namespace) -> dict[str, Any]:
    data = pd.read_csv(args.data, parse_dates=["datadate"])
    required = {"datadate", "tic", "adjcp", *INDICATOR_COLUMNS}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if data.empty:
        raise ValueError("Dataset is empty.")
    if data["datadate"].isna().any() or data["tic"].isna().any():
        raise ValueError("Dataset contains missing dates or ticker symbols.")
    for column in ("adjcp", *INDICATOR_COLUMNS):
        data[column] = pd.to_numeric(data[column], errors="coerce")
        if not np.isfinite(data[column]).all():
            raise ValueError(f"Dataset contains invalid values in {column}.")
    if data.duplicated(["datadate", "tic"]).any():
        raise ValueError("Dataset contains duplicate date/ticker rows.")
    expected_tickers = data["tic"].nunique()
    if not data.groupby("datadate")["tic"].nunique().eq(expected_tickers).all():
        raise ValueError("Every date must contain data for every ticker.")
    if args.perturbation_samples < 1:
        raise ValueError("--perturbation-samples must be positive")
    if args.timesteps < 1:
        raise ValueError("--timesteps must be positive")
    if args.perturbation_size <= 0:
        raise ValueError("--perturbation-size must be positive")
    if args.stress_noise_size < 0 or args.train_noise_size < 0:
        raise ValueError("Stress and training noise sizes must be non-negative")
    if args.consistency_coef < 0:
        raise ValueError("--consistency-coef must be non-negative")
    if args.consistency_samples < 1:
        raise ValueError("--consistency-samples must be positive")
    if args.consistency_perturbation_size <= 0:
        raise ValueError("--consistency-perturbation-size must be positive")
    if not 0 < args.threshold_quantile < 1:
        raise ValueError("--threshold-quantile must be between 0 and 1")
    if not 0 < args.train_fraction < 1 or not 0 < args.validation_fraction < 1:
        raise ValueError("Split fractions must be between zero and one.")
    if args.train_fraction + args.validation_fraction >= 1:
        raise ValueError("Train and validation fractions must sum to less than one.")
    feature_names = tuple(dict.fromkeys(
        name.strip() for name in args.feature_sets.split(",") if name.strip()
    ))
    if not feature_names:
        raise ValueError("Select at least one feature set.")
    unknown_features = sorted(set(feature_names) - set(FEATURE_GROUPS))
    if unknown_features:
        raise ValueError(
            f"Unknown feature sets {unknown_features}; choose from {sorted(FEATURE_GROUPS)}."
        )
    training_modes = tuple(dict.fromkeys(
        name.strip() for name in args.training_modes.split(",") if name.strip()
    ))
    valid_modes = {"none", "observation", "consistency", "combined"}
    unknown_modes = sorted(set(training_modes) - valid_modes)
    if not training_modes or unknown_modes:
        raise ValueError(
            f"Unknown or empty training modes {unknown_modes}; choose from {sorted(valid_modes)}."
        )
    perturb_groups = tuple(dict.fromkeys(
        name.strip() for name in args.perturb_state_groups.split(",") if name.strip()
    ))
    if not perturb_groups:
        raise ValueError("Select at least one perturbation state group.")
    # Validate group names before constructing any environment.
    state_scales(1 + 2 * 1 + 1, 1, 1, perturb_groups)

    train_data, validation_data, test_data = split_dates(
        data, args.train_fraction, args.validation_fraction
    )
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.torch_threads)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(args.experiment)

    summary_rows = []
    quality_frames = []
    decision_frames = []
    feature_reports = {}

    for feature_set in feature_names:
        feature_columns = FEATURE_GROUPS[feature_set]
        missing_features = sorted(set(feature_columns) - set(data.columns))
        if missing_features:
            raise ValueError(
                f"Dataset is missing {feature_set} features: {missing_features}"
            )
        for training_mode in training_modes:
            print(f"Training {feature_set} with mode={training_mode}", flush=True)
            train_env = FeatureTradingEnv(train_data, feature_columns, train_data)
            scales = state_scales(
                train_env.observation_size, train_env.stock_dim,
                len(feature_columns), perturb_groups,
            )
            wrapped_env: gym.Env = train_env
            if training_mode in {"observation", "combined"}:
                wrapped_env = ObservationNoiseWrapper(
                    train_env, scales, args.train_noise_size
                )
            vector_env = DummyVecEnv([lambda env=wrapped_env: env])
            if training_mode in {"consistency", "combined"}:
                model = RobustPPO(
                    "MlpPolicy", vector_env, verbose=0,
                    seed=args.seed,
                    consistency_coef=args.consistency_coef,
                    consistency_samples=args.consistency_samples,
                    consistency_perturbation_size=args.consistency_perturbation_size,
                    consistency_scales=scales.tolist(),
                )
            else:
                model = StablePPO("MlpPolicy", vector_env, verbose=0, seed=args.seed)
            model.learn(total_timesteps=args.timesteps)
            vector_env.close()

            model_dir = args.model_dir / training_mode / feature_set
            output_dir = args.output_dir / training_mode / feature_set
            model_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            model_path = model_dir / "ppo_spsa"
            model.save(model_path)

            validation_summary, validation_frame = evaluate(
                model, validation_data, train_data, feature_columns, scales,
                args.perturbation_samples, args.perturbation_size, args.seed + 1,
            )
            validation_stress, validation_stress_frame = evaluate(
                model, validation_data, train_data, feature_columns, scales,
                args.perturbation_samples, args.perturbation_size, args.seed + 1,
                action_noise_size=args.stress_noise_size,
            )
            thresholds = {
                column: float(validation_frame[column].quantile(args.threshold_quantile))
                for column in UNCERTAINTY_COLUMNS
            }
            test_baseline, test_frame = evaluate(
                model, test_data, train_data, feature_columns, scales,
                args.perturbation_samples, args.perturbation_size, args.seed + 2,
            )
            test_stress, test_stress_frame = evaluate(
                model, test_data, train_data, feature_columns, scales,
                args.perturbation_samples, args.perturbation_size, args.seed + 2,
                action_noise_size=args.stress_noise_size,
            )
            quality = uncertainty_quality(test_frame)
            quality["feature_set"] = feature_set
            quality["training_mode"] = training_mode
            quality_frames.append(quality)
            decision_frames.extend([
                validation_frame.assign(
                    feature_set=feature_set, training_mode=training_mode,
                    period="validation", policy="clean",
                ),
                validation_stress_frame.assign(
                    feature_set=feature_set, training_mode=training_mode,
                    period="validation", policy="stress",
                ),
                test_frame.assign(
                    feature_set=feature_set, training_mode=training_mode,
                    period="test", policy="clean",
                ),
                test_stress_frame.assign(
                    feature_set=feature_set, training_mode=training_mode,
                    period="test", policy="stress",
                ),
            ])

            interventions = {}
            for column in UNCERTAINTY_COLUMNS:
                result, frame = evaluate(
                    model, test_data, train_data, feature_columns, scales,
                    args.perturbation_samples, args.perturbation_size, args.seed + 2,
                    threshold_column=column, threshold=thresholds[column],
                )
                interventions[column] = result
                decision_frames.append(frame.assign(
                    feature_set=feature_set, training_mode=training_mode,
                    period="test", policy=f"intervene_{column}",
                ))
                summary_rows.append({
                    "feature_set": feature_set, "training_mode": training_mode,
                    "policy": f"intervene_{column}", **result,
                })

            summary_rows.extend([
                {"feature_set": feature_set, "training_mode": training_mode,
                 "policy": "clean", **test_baseline},
                {"feature_set": feature_set, "training_mode": training_mode,
                 "policy": "stress", **test_stress},
            ])
            feature_report = {
                "training_mode": training_mode,
                "feature_columns": list(feature_columns),
                "training_robustness": {
                    "observation_noise_size": (
                        args.train_noise_size
                        if training_mode in {"observation", "combined"} else 0.0
                    ),
                    "consistency_coef": (
                        args.consistency_coef
                        if training_mode in {"consistency", "combined"} else 0.0
                    ),
                    "consistency_samples": args.consistency_samples,
                    "consistency_perturbation_size": args.consistency_perturbation_size,
                    "perturb_state_groups": list(perturb_groups),
                },
                "validation_clean": validation_summary,
                "validation_stress": validation_stress,
                "test_clean": test_baseline,
                "test_stress": test_stress,
                "validation_thresholds": thresholds,
                "test_interventions": interventions,
                "model": str(model_path) + ".zip",
            }
            report_key = f"{training_mode}/{feature_set}"
            feature_reports[report_key] = feature_report
            feature_output = output_dir / "results.json"
            feature_output.write_text(
                json.dumps(feature_report, indent=2, allow_nan=False) + "\n"
            )

            with mlflow.start_run(run_name=f"{training_mode}-{feature_set}") as tracking_run:
                mlflow.log_params({
                    "algorithm": "PPO",
                    "training_mode": training_mode,
                    "feature_set": feature_set,
                    "feature_columns": ",".join(feature_columns),
                    "train_fraction": args.train_fraction,
                    "validation_fraction": args.validation_fraction,
                    "test_fraction": 1 - args.train_fraction - args.validation_fraction,
                    "timesteps": args.timesteps,
                    "training_noise_size": args.train_noise_size,
                    "consistency_coef": args.consistency_coef,
                    "consistency_samples": args.consistency_samples,
                    "consistency_perturbation_size": args.consistency_perturbation_size,
                    "perturb_state_groups": ",".join(perturb_groups),
                    "stress_noise_size": args.stress_noise_size,
                    "perturbation_samples": args.perturbation_samples,
                    "perturbation_size": args.perturbation_size,
                    "threshold_quantile": args.threshold_quantile,
                    "seed": args.seed,
                    "training_dates": train_data["datadate"].nunique(),
                    "validation_dates": validation_data["datadate"].nunique(),
                    "test_dates": test_data["datadate"].nunique(),
                })
                mlflow.log_metrics(finite_metrics("validation_clean", validation_summary))
                mlflow.log_metrics(finite_metrics("validation_stress", validation_stress))
                mlflow.log_metrics(finite_metrics("test_clean", test_baseline))
                mlflow.log_metrics(finite_metrics("test_stress", test_stress))
                for measure, result in interventions.items():
                    mlflow.log_metrics(finite_metrics(f"test_{measure}", result))
                for row in quality.drop(
                    columns=["feature_set", "training_mode"]
                ).to_dict(orient="records"):
                    measure = row["uncertainty_measure"]
                    for metric, value in row.items():
                        if metric != "uncertainty_measure" and value is not None and np.isfinite(value):
                            mlflow.log_metric(f"quality_{measure}_{metric}", float(value))
                mlflow.log_artifact(str(args.data), artifact_path="data")
                mlflow.log_artifact(str(feature_output), artifact_path="results")
                mlflow.log_artifact(str(model_path) + ".zip", artifact_path="models")
                mlflow.set_tag("method", "SPSA-guided robust PPO")
                mlflow.set_tag("adverse_decision_definition", "next-step portfolio return < 0")
                feature_report["mlflow_run_id"] = tracking_run.info.run_id

    summary = pd.DataFrame(summary_rows)
    quality = pd.concat(quality_frames, ignore_index=True)
    decisions = pd.concat(decision_frames, ignore_index=True)
    summary_path = args.output_dir / "comparison.csv"
    quality_path = args.output_dir / "uncertainty_quality.csv"
    decisions_path = args.output_dir / "decision_metrics.csv"
    report_path = args.output_dir / "summary.json"
    summary.to_csv(summary_path, index=False)
    quality.to_csv(quality_path, index=False)
    decisions.to_csv(decisions_path, index=False)
    report = {
        "experiment": "SPSA-guided robust PPO and feature-family comparison",
        "interpretation": (
            "Perturbation sensitivity and action instability are exploratory "
            "uncertainty proxies, not calibrated failure probabilities."
        ),
        "parameters": {
            "data": str(args.data),
            "feature_sets": list(feature_names),
            "training_modes": list(training_modes),
            "train_noise_size": args.train_noise_size,
            "consistency_coef": args.consistency_coef,
            "consistency_samples": args.consistency_samples,
            "consistency_perturbation_size": args.consistency_perturbation_size,
            "perturb_state_groups": list(perturb_groups),
            "stress_noise_size": args.stress_noise_size,
            "train_fraction": args.train_fraction,
            "validation_fraction": args.validation_fraction,
            "test_fraction": 1 - args.train_fraction - args.validation_fraction,
            "timesteps": args.timesteps,
            "perturbation_samples": args.perturbation_samples,
            "perturbation_size": args.perturbation_size,
            "threshold_quantile": args.threshold_quantile,
            "seed": args.seed,
            "train_dates": [
                str(train_data["datadate"].min().date()),
                str(train_data["datadate"].max().date()),
            ],
            "validation_dates": [
                str(validation_data["datadate"].min().date()),
                str(validation_data["datadate"].max().date()),
            ],
            "test_dates": [
                str(test_data["datadate"].min().date()),
                str(test_data["datadate"].max().date()),
            ],
        },
        "feature_results": feature_reports,
        "comparison_csv": str(summary_path),
        "uncertainty_quality_csv": str(quality_path),
        "decision_metrics_csv": str(decisions_path),
    }
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with mlflow.start_run(run_name="robustness-mode-comparison"):
        mlflow.log_params({
            "feature_sets": ",".join(feature_names),
            "training_modes": ",".join(training_modes),
            "timesteps": args.timesteps,
            "seed": args.seed,
            "perturbation_samples": args.perturbation_samples,
            "train_noise_size": args.train_noise_size,
            "consistency_coef": args.consistency_coef,
            "stress_noise_size": args.stress_noise_size,
        })
        mlflow.log_artifact(str(report_path), artifact_path="results")
        mlflow.log_artifact(str(summary_path), artifact_path="results")
        mlflow.log_artifact(str(quality_path), artifact_path="results")
        mlflow.log_artifact(str(decisions_path), artifact_path="results")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate SPSA perturbation-based uncertainty for PPO trading."
    )
    parser.add_argument("--data", type=Path, default=Path("data/processed.csv"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/spsa_uncertainty")
    )
    parser.add_argument("--model-dir", type=Path, default=Path("models/spsa"))
    parser.add_argument("--experiment", default="spsa-uncertainty")
    parser.add_argument(
        "--feature-sets",
        default=",".join(FEATURE_GROUPS),
        help=f"Comma-separated feature sets: {', '.join(FEATURE_GROUPS)}",
    )
    parser.add_argument("--timesteps", type=int, default=2_000)
    parser.add_argument("--train-fraction", type=float, default=0.6)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--perturbation-samples", type=int, default=5)
    parser.add_argument("--perturbation-size", type=float, default=0.05)
    parser.add_argument(
        "--training-modes", default="none,observation",
        help="Comma-separated modes: none, observation, consistency, combined",
    )
    parser.add_argument("--train-noise-size", type=float, default=0.05)
    parser.add_argument("--stress-noise-size", type=float, default=0.05)
    parser.add_argument("--consistency-coef", type=float, default=0.01)
    parser.add_argument("--consistency-samples", type=int, default=1)
    parser.add_argument("--consistency-perturbation-size", type=float, default=0.05)
    parser.add_argument("--perturb-state-groups", default="market_features")
    parser.add_argument("--threshold-quantile", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.timesteps = min(args.timesteps, 256)
        args.perturbation_samples = min(args.perturbation_samples, 3)
    if args.torch_threads < 1:
        parser.error("--torch-threads must be positive")
    report = run(args)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
