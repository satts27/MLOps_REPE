"""Persist daily forecasts, score matured outcomes, and log quality to MLflow."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pymongo import MongoClient, UpdateOne

BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

PREDICTIONS_COLLECTION = "online_predictions"
MARKET_COLLECTION = "market_data"


def as_utc_datetime(value: Any) -> datetime:
    """Normalize pandas, date, and Mongo date values to UTC midnight/date time."""
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    return timestamp.normalize().to_pydatetime()


def model_fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score_rows(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    """Calculate one-day forecast metrics from already-scored records."""
    valid = [
        row for row in rows
        if row.get("predicted_return") is not None
        and row.get("realized_return_clipped") is not None
        and math.isfinite(float(row["predicted_return"]))
        and math.isfinite(float(row["realized_return_clipped"]))
    ]
    if not valid:
        return {"evaluated_count": 0}

    predicted = np.asarray([row["predicted_return"] for row in valid], dtype=float)
    actual = np.asarray([row["realized_return_clipped"] for row in valid], dtype=float)
    errors = predicted - actual
    baseline_errors = actual  # Zero-return forecast minus realized return.
    raw_actual = np.asarray([row["realized_return"] for row in valid], dtype=float)
    raw_errors = predicted - raw_actual
    directional = np.sign(predicted) == np.sign(actual)
    return {
        "evaluated_count": len(valid),
        "forecast_mae": float(np.mean(np.abs(errors))),
        "forecast_rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "forecast_bias": float(np.mean(errors)),
        "directional_accuracy": float(np.mean(directional)),
        "baseline_zero_mae": float(np.mean(np.abs(baseline_errors))),
        "forecast_mae_unclipped": float(np.mean(np.abs(raw_errors))),
    }


def strategy_metrics(rows: list[dict[str, Any]], transaction_cost: float = 0.001) -> dict[str, float]:
    """Paper-simulate continuous RL actions as daily positions, equally weighted by ticker."""
    by_ticker: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("rl_action") is None or row.get("realized_return") is None:
            continue
        if not math.isfinite(float(row["rl_action"])) or not math.isfinite(float(row["realized_return"])):
            continue
        by_ticker.setdefault(row["ticker"], []).append(row)

    per_day: dict[date, list[float]] = {}
    turnover_values = []
    exposure_values = []
    for ticker_rows in by_ticker.values():
        previous_position = 0.0
        for row in sorted(ticker_rows, key=lambda item: item["as_of_date"]):
            position = float(np.clip(row["rl_action"], -1.0, 1.0))
            realized = float(row["realized_return"])
            turnover = abs(position - previous_position)
            net_return = position * realized - turnover * transaction_cost
            as_of = pd.Timestamp(row["as_of_date"]).date()
            per_day.setdefault(as_of, []).append(net_return)
            turnover_values.append(turnover)
            exposure_values.append(abs(position))
            previous_position = position

    if not per_day:
        return {}
    daily_returns = np.asarray(
        [np.mean(per_day[day]) for day in sorted(per_day)], dtype=float
    )
    equity = np.cumprod(1.0 + daily_returns)
    running_peak = np.maximum.accumulate(np.concatenate(([1.0], equity)))[1:]
    drawdown = equity / running_peak - 1.0
    volatility = float(np.std(daily_returns, ddof=1)) if len(daily_returns) > 1 else 0.0
    sharpe = (
        float(np.sqrt(252.0) * np.mean(daily_returns) / volatility)
        if volatility > 0
        else 0.0
    )
    buy_hold_daily = np.asarray(
        [
            np.mean([
                float(row["realized_return"])
                for ticker_rows in by_ticker.values()
                for row in ticker_rows
                if pd.Timestamp(row["as_of_date"]).date() == day
            ])
            for day in sorted(per_day)
        ],
        dtype=float,
    )
    return {
        "strategy_net_return": float(equity[-1] - 1.0),
        "strategy_sharpe": sharpe,
        "strategy_max_drawdown": float(np.min(drawdown)),
        "strategy_turnover": float(np.mean(turnover_values)),
        "strategy_exposure": float(np.mean(exposure_values)),
        "buy_hold_return": float(np.prod(1.0 + buy_hold_daily) - 1.0),
        "cash_return": 0.0,
    }


def persist_predictions(database, predictions: pd.DataFrame, model_version: str,
                        transformer_version: str, generated_at: datetime) -> int:
    operations = []
    for row in predictions.to_dict(orient="records"):
        if row.get("Signal") == "ERROR" or pd.isna(row.get("Transformer Return")):
            continue
        ticker = str(row["Ticker"]).upper()
        as_of = as_utc_datetime(row["As Of Date"])
        market_row = database[MARKET_COLLECTION].find_one(
            {"ticker": ticker, "trading_date": as_of},
            {"_id": 0, "adj_close": 1},
        )
        if market_row is None:
            raise RuntimeError(
                f"No ingested market row for {ticker} on {as_of.date()}; "
                "refusing to persist a forecast with unverified/stale input data."
            )
        if not np.isclose(
            float(market_row["adj_close"]),
            float(row["Latest Adj Close"]),
            rtol=1e-5,
            atol=1e-4,
        ):
            raise RuntimeError(
                f"Market close mismatch for {ticker} on {as_of.date()}; "
                "verify that ingestion and inference use the same price snapshot."
            )
        document = {
            "ticker": ticker,
            "as_of_date": as_of,
            "horizon_trading_days": 1,
            "predicted_return": float(row["Transformer Return"]),
            "rl_action": float(row["RL Action"]),
            "signal": str(row["Signal"]),
            "reference_adj_close": float(row["Latest Adj Close"]),
            "model_version": model_version,
            "transformer_version": transformer_version,
            "algorithm": str(row["Algorithm"]),
            "generated_at": generated_at,
            "outcome_status": "pending",
        }
        identity = {
            "ticker": ticker,
            "as_of_date": as_of,
            "model_version": model_version,
            "transformer_version": transformer_version,
            "horizon_trading_days": 1,
        }
        operations.append(
            UpdateOne(identity, {"$setOnInsert": document}, upsert=True)
        )
    if operations:
        database[PREDICTIONS_COLLECTION].bulk_write(operations, ordered=False)
    return len(operations)


def score_pending(database) -> list[dict[str, Any]]:
    collection = database[PREDICTIONS_COLLECTION]
    pending = collection.find({"outcome_status": "pending"})
    scored: list[dict[str, Any]] = []
    for prediction in pending:
        next_market_row = database[MARKET_COLLECTION].find_one(
            {
                "ticker": prediction["ticker"],
                "trading_date": {"$gt": prediction["as_of_date"]},
                "adj_close": {"$type": "number", "$gt": 0},
            },
            sort=[("trading_date", 1)],
            projection={"trading_date": 1, "adj_close": 1},
        )
        if next_market_row is None:
            continue

        realized = (
            float(next_market_row["adj_close"])
            / float(prediction["reference_adj_close"])
            - 1.0
        )
        update = {
            "outcome_status": "scored",
            "target_date": next_market_row["trading_date"],
            "realized_return": realized,
            "realized_return_clipped": float(np.clip(realized, -0.2, 0.2)),
            "scored_at": datetime.now(timezone.utc),
        }
        collection.update_one(
            {"_id": prediction["_id"], "outcome_status": "pending"},
            {"$set": update},
        )
        scored.append({**prediction, **update})
    return scored


def evaluate_model(
    database,
    model_version: str,
    transformer_version: str,
    window: int | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    query: dict[str, Any] = {
        "outcome_status": "scored",
        "model_version": model_version,
        "transformer_version": transformer_version,
    }
    collection = database[PREDICTIONS_COLLECTION]
    if window is not None:
        dates = sorted(collection.distinct("as_of_date", query))[-window:]
        query["as_of_date"] = {"$in": dates}
    rows = list(collection.find(query).sort("as_of_date", -1))
    overall = {**score_rows(rows), **strategy_metrics(rows)}
    by_ticker = {
        ticker: {
            **score_rows([row for row in rows if row["ticker"] == ticker]),
            **strategy_metrics([row for row in rows if row["ticker"] == ticker]),
        }
        for ticker in sorted({row["ticker"] for row in rows})
    }
    return overall, by_ticker


def log_mlflow(
    database,
    model_version: str,
    transformer_version: str,
    evaluated: int,
    rolling_window: int,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    import mlflow

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI must point to a persistent MLflow tracking server.")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(os.getenv("MLFLOW_EXPERIMENT_NAME", "multimodal-online-quality"))
    overall, by_ticker = evaluate_model(
        database, model_version, transformer_version, rolling_window
    )
    as_of = datetime.now(timezone.utc).date().isoformat()
    with mlflow.start_run(run_name=f"online-quality-{as_of}"):
        mlflow.set_tags({
            "run_type": "online_quality",
            "evaluation_date": as_of,
            "model_version": model_version,
            "transformer_version": transformer_version,
            "quality_status": "scored" if overall["evaluated_count"] else "insufficient_data",
        })
        mlflow.log_param("rolling_window_trading_days", rolling_window)
        mlflow.log_metric("newly_scored_count", evaluated)
        for name, value in overall.items():
            mlflow.log_metric(name, value)
        for ticker, metrics in by_ticker.items():
            safe_ticker = ticker.lower()
            for name, value in metrics.items():
                mlflow.log_metric(f"{safe_ticker}_{name}", value)
        if overall.get("evaluated_count", 0) >= 20:
            status = (
                "beats_zero_baseline"
                if overall["forecast_mae"] < overall["baseline_zero_mae"]
                else "zero_baseline_better"
            )
            mlflow.set_tag("quality_status", status)
        else:
            mlflow.set_tag("quality_status", "insufficient_data")
    return overall, by_ticker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-csv", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--transformer-checkpoint", type=Path, required=True)
    parser.add_argument("--rolling-window", type=int, default=20)
    args = parser.parse_args()

    mongo_uri = os.getenv("MONGODB_URI")
    if not mongo_uri:
        raise RuntimeError("MONGODB_URI is required to persist and score online predictions.")
    predictions = pd.read_csv(args.predictions_csv)
    required_columns = {"Ticker", "Signal", "RL Action", "Transformer Return", "As Of Date", "Latest Adj Close", "Algorithm"}
    missing = required_columns - set(predictions.columns)
    if missing:
        raise ValueError(f"Prediction file is missing required columns: {sorted(missing)}")
    successful_predictions = predictions[
        (predictions["Signal"] != "ERROR")
        & predictions["Transformer Return"].notna()
    ]
    if successful_predictions.empty:
        raise RuntimeError("No valid predictions were produced; refusing an empty monitoring run.")
    if args.rolling_window < 1:
        raise ValueError("--rolling-window must be positive")

    client = MongoClient(mongo_uri, serverSelectionTimeoutMS=10000)
    try:
        client.admin.command("ping")
        database = client[os.getenv("MONGODB_DATABASE", "mlops_repe")]
        database[PREDICTIONS_COLLECTION].create_index(
            [
                ("ticker", 1),
                ("as_of_date", 1),
                ("model_version", 1),
                ("transformer_version", 1),
                ("horizon_trading_days", 1),
            ],
            unique=True,
        )
        newly_scored = score_pending(database)
        model_version = model_fingerprint(args.model_path)
        transformer_version = model_fingerprint(args.transformer_checkpoint)
        generated_at = datetime.now(timezone.utc)
        saved_count = persist_predictions(
            database, predictions, model_version, transformer_version, generated_at
        )
        newly_scored_current_model = sum(
            row["model_version"] == model_version
            and row["transformer_version"] == transformer_version
            for row in newly_scored
        )
        overall, _ = log_mlflow(
            database,
            model_version,
            transformer_version,
            newly_scored_current_model,
            args.rolling_window,
        )
        print(
            f"Persisted {saved_count} forecasts; scored {len(newly_scored)} matured outcomes; "
            f"rolling metrics: {overall}"
        )
        status = "insufficient_data"
        if overall.get("evaluated_count", 0) >= 20:
            status = (
                "beats_zero_baseline"
                if overall["forecast_mae"] < overall["baseline_zero_mae"]
                else "zero_baseline_better"
            )
        summary_path = BASE_DIR / "outputs" / "online_quality_summary.md"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "## Online model quality",
            "",
            f"- Quality status: `{status}`",
            f"- New forecasts persisted: {saved_count}",
            f"- Outcomes scored this run: {len(newly_scored)}",
            f"- Rolling evaluation count: {overall.get('evaluated_count', 0)}",
        ]
        for metric in (
            "forecast_mae", "forecast_rmse", "directional_accuracy",
            "forecast_bias", "baseline_zero_mae", "strategy_net_return",
            "strategy_sharpe", "strategy_max_drawdown", "strategy_turnover",
            "buy_hold_return",
        ):
            if metric in overall:
                lines.append(f"- {metric}: {overall[metric]:.6f}")
        Path(os.getenv("GITHUB_STEP_SUMMARY", summary_path)).write_text(
            "\n".join(lines) + "\n",
            encoding="utf-8",
        )
    finally:
        client.close()


if __name__ == "__main__":
    main()
