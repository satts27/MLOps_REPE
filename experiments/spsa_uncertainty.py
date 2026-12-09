from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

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


def state_scales(observation_size: int) -> np.ndarray:
    return np.ones(observation_size, dtype=np.float32)


def policy_action(model: PPO, observation: np.ndarray) -> np.ndarray:
    action, _ = model.predict(observation, deterministic=True)
    return np.asarray(action, dtype=np.float32).reshape(-1)


def estimate_uncertainty(
    model: PPO,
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
    model: PPO,
    data: pd.DataFrame,
    training_data: pd.DataFrame,
    feature_columns: tuple[str, ...],
    scales: np.ndarray,
    perturbation_samples: int,
    perturbation_size: float,
    seed: int,
    threshold_column: str | None = None,
    threshold: float | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    env = FeatureTradingEnv(data, feature_columns, training_data)
    observation, _ = env.reset()
    rng = np.random.default_rng(seed)
    rows = []
    while env.day < len(env.df.index.unique()) - 1:
        action, signals = estimate_uncertainty(
            model,
            np.asarray(observation, dtype=np.float32),
            scales,
            rng,
            perturbation_samples,
            perturbation_size,
        )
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
        print(f"Training feature set: {feature_set}", flush=True)
        train_env = FeatureTradingEnv(train_data, feature_columns, train_data)
        vector_env = DummyVecEnv([lambda: train_env])
        model = PPO("MlpPolicy", vector_env, verbose=0, seed=args.seed)
        model.learn(total_timesteps=args.timesteps)

        model_dir = args.model_dir / feature_set
        output_dir = args.output_dir / feature_set
        model_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "ppo_spsa"
        model.save(model_path)
        scales = state_scales(train_env.observation_size)

        validation_summary, validation_frame = evaluate(
            model, validation_data, train_data, feature_columns, scales,
            args.perturbation_samples, args.perturbation_size, args.seed + 1,
        )
        thresholds = {
            column: float(validation_frame[column].quantile(args.threshold_quantile))
            for column in UNCERTAINTY_COLUMNS
        }
        test_baseline, test_frame = evaluate(
            model, test_data, train_data, feature_columns, scales,
            args.perturbation_samples, args.perturbation_size, args.seed + 2,
        )
        quality = uncertainty_quality(test_frame)
        quality["feature_set"] = feature_set
        quality_frames.append(quality)
        decision_frames.extend([
            validation_frame.assign(
                feature_set=feature_set, period="validation", policy="baseline"
            ),
            test_frame.assign(
                feature_set=feature_set, period="test", policy="baseline"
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
                feature_set=feature_set,
                period="test",
                policy=f"intervene_{column}",
            ))
            summary_rows.append({
                "feature_set": feature_set,
                "policy": f"intervene_{column}",
                **result,
            })

        summary_rows.append({
            "feature_set": feature_set,
            "policy": "baseline",
            **test_baseline,
        })
        feature_report = {
            "feature_columns": list(feature_columns),
            "validation_baseline": validation_summary,
            "test_baseline": test_baseline,
            "validation_thresholds": thresholds,
            "test_interventions": interventions,
            "model": str(model_path) + ".zip",
        }
        feature_reports[feature_set] = feature_report
        feature_output = output_dir / "results.json"
        feature_output.write_text(
            json.dumps(feature_report, indent=2, allow_nan=False) + "\n"
        )

        with mlflow.start_run(run_name=feature_set) as tracking_run:
            mlflow.log_params({
                "algorithm": "PPO",
                "feature_set": feature_set,
                "feature_columns": ",".join(feature_columns),
                "train_fraction": args.train_fraction,
                "validation_fraction": args.validation_fraction,
                "test_fraction": 1 - args.train_fraction - args.validation_fraction,
                "timesteps": args.timesteps,
                "perturbation_samples": args.perturbation_samples,
                "perturbation_size": args.perturbation_size,
                "threshold_quantile": args.threshold_quantile,
                "seed": args.seed,
                "training_dates": train_data["datadate"].nunique(),
                "validation_dates": validation_data["datadate"].nunique(),
                "test_dates": test_data["datadate"].nunique(),
            })
            mlflow.log_metrics(finite_metrics("validation", validation_summary))
            mlflow.log_metrics(finite_metrics("test_baseline", test_baseline))
            for measure, result in interventions.items():
                mlflow.log_metrics(finite_metrics(f"test_{measure}", result))
            for row in quality.drop(columns="feature_set").to_dict(orient="records"):
                measure = row["uncertainty_measure"]
                for metric, value in row.items():
                    if (
                        metric != "uncertainty_measure"
                        and value is not None
                        and np.isfinite(value)
                    ):
                        mlflow.log_metric(
                            f"quality_{measure}_{metric}", float(value)
                        )
            mlflow.log_artifact(str(args.data), artifact_path="data")
            mlflow.log_artifact(str(feature_output), artifact_path="results")
            mlflow.log_artifact(str(model_path) + ".zip", artifact_path="models")
            mlflow.set_tag("method", "SPSA observation perturbation")
            mlflow.set_tag(
                "reference", "Spall (2000), Simultaneous Perturbation Method"
            )
            mlflow.set_tag(
                "adverse_decision_definition", "next-step portfolio return < 0"
            )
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
        "experiment": "SPSA uncertainty and feature-family comparison",
        "interpretation": (
            "Perturbation sensitivity and action instability are exploratory "
            "uncertainty proxies, not calibrated failure probabilities."
        ),
        "parameters": {
            "data": str(args.data),
            "feature_sets": list(feature_names),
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
    with mlflow.start_run(run_name="feature-family-comparison"):
        mlflow.log_params({
            "feature_sets": ",".join(feature_names),
            "timesteps": args.timesteps,
            "seed": args.seed,
            "perturbation_samples": args.perturbation_samples,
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
