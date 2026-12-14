import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from stable_baselines3.common.vec_env import DummyVecEnv

from experiments.spsa_uncertainty import (
    FeatureTradingEnv,
    ObservationNoiseWrapper,
    RobustPPO,
    state_scales,
)


def make_market_data(date_count=12):
    rows = []
    dates = pd.date_range("2024-01-01", periods=date_count, freq="B")
    for day, date in enumerate(dates):
        for ticker_index, ticker in enumerate(("AAA", "BBB")):
            rows.append({
                "datadate": date,
                "tic": ticker,
                "adjcp": 100.0 + ticker_index * 10 + day,
                "macd": float(day + ticker_index),
            })
    frame = pd.DataFrame(rows).sort_values(["datadate", "tic"]).reset_index(drop=True)
    frame.index = pd.factorize(frame["datadate"])[0]
    return frame


class SPSARobustTests(unittest.TestCase):
    def setUp(self):
        self.data = make_market_data()
        self.features = ("macd",)
        self.base_env = FeatureTradingEnv(self.data, self.features, self.data)

    def test_state_scales_target_exact_observation_groups(self):
        scales = state_scales(
            observation_size=7,
            ticker_count=2,
            feature_count=1,
            groups=("market_features",),
        )
        np.testing.assert_array_equal(scales, [0, 0, 0, 0, 0, 1, 1])
        all_groups = state_scales(7, 2, 1, ("cash", "prices", "holdings", "market_features"))
        np.testing.assert_array_equal(all_groups, np.ones(7, dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "Unknown perturbation"):
            state_scales(7, 2, 1, ("unknown",))

    def test_observation_wrapper_only_perturbs_selected_features(self):
        scales = state_scales(7, 2, 1, ("market_features",))
        wrapped = ObservationNoiseWrapper(
            FeatureTradingEnv(self.data, self.features, self.data), scales, 0.1
        )
        obs, _ = wrapped.reset(seed=19)
        clean, _ = FeatureTradingEnv(self.data, self.features, self.data).reset(seed=19)
        self.assertEqual(obs.dtype, np.float32)
        np.testing.assert_array_equal(obs[:5], clean[:5])
        delta = obs[5:] - clean[5:]
        self.assertTrue(np.any(delta != 0))
        np.testing.assert_allclose(np.abs(delta), np.full(2, 0.1), atol=1e-6)
        self.assertEqual(obs.shape, (7,))

    def test_observation_noise_is_seed_reproducible(self):
        scales = state_scales(7, 2, 1, ("market_features",))
        observations = []
        for _ in range(2):
            env = ObservationNoiseWrapper(
                FeatureTradingEnv(self.data, self.features, self.data), scales, 0.1
            )
            obs, _ = env.reset(seed=73)
            observations.append(obs)
        np.testing.assert_array_equal(observations[0], observations[1])

    def test_consistency_ppo_trains_saves_and_reloads(self):
        scales = state_scales(7, 2, 1, ("market_features",))
        vec_env = DummyVecEnv([
            lambda: FeatureTradingEnv(self.data, self.features, self.data)
        ])
        model = RobustPPO(
            "MlpPolicy",
            vec_env,
            n_steps=8,
            batch_size=4,
            n_epochs=1,
            verbose=0,
            seed=5,
            consistency_coef=0.01,
            consistency_samples=2,
            consistency_perturbation_size=0.05,
            consistency_scales=scales.tolist(),
        )
        model.learn(total_timesteps=16)
        consistency_loss = model.logger.name_to_value["train/consistency_loss"]
        self.assertTrue(np.isfinite(consistency_loss))
        self.assertGreater(consistency_loss, 0)
        observation = vec_env.reset()
        action, _ = model.predict(observation, deterministic=True)
        self.assertEqual(action.shape, (1, 2))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "robust_ppo"
            model.save(path)
            loaded = RobustPPO.load(path, env=vec_env)
            loaded_action, _ = loaded.predict(observation, deterministic=True)
            self.assertEqual(loaded_action.shape, (1, 2))
            self.assertTrue(path.with_suffix(".zip").is_file())
        vec_env.close()


if __name__ == "__main__":
    unittest.main()
