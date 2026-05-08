from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


@dataclass
class WindowMetrics:
    window: str
    samples: int
    positive_rate: float
    avg_confidence: float
    avg_positive_confidence: float
    avg_negative_confidence: float
    brier_score: float
    average_precision: float
    auc: float
    precision_at_50_recall: float
    recall_at_80_precision: float


def generate_synthetic_monitoring_data(
    days: int = 120,
    samples_per_day: int = 250,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records: list[dict[str, float | int | str]] = []
    base_date = pd.Timestamp.today().normalize() - pd.Timedelta(days=days - 1)

    for i in range(days):
        date = base_date + pd.Timedelta(days=i)

        # Simulated population drift after day 70
        drift_factor = max(0.0, (i - 70) / 50)
        x1 = rng.normal(loc=0.0 + 0.8 * drift_factor, scale=1.0 + 0.2 * drift_factor, size=samples_per_day)
        x2 = rng.normal(loc=0.0 - 0.5 * drift_factor, scale=1.0, size=samples_per_day)

        # True process slightly changes over time
        logit_true = 1.1 * x1 - 0.9 * x2 + rng.normal(0, 0.55, samples_per_day) + 0.3 * np.sin(i / 14)
        prob_true = 1 / (1 + np.exp(-logit_true))
        y_true = rng.binomial(1, prob_true)

        # Deployed model confidence becomes miscalibrated with drift
        model_bias = -0.6 * drift_factor
        model_logit = 0.9 * x1 - 0.7 * x2 + model_bias + rng.normal(0, 0.75, samples_per_day)
        y_score = 1 / (1 + np.exp(-model_logit))

        for j in range(samples_per_day):
            records.append(
                {
                    "timestamp": date + pd.Timedelta(minutes=j),
                    "x1": float(x1[j]),
                    "x2": float(x2[j]),
                    "y_true": int(y_true[j]),
                    "y_score": float(y_score[j]),
                }
            )

    df = pd.DataFrame(records)
    df["y_pred"] = (df["y_score"] >= 0.5).astype(int)
    return df


def _window_to_rule(window: str) -> str:
    mapping = {"daily": "D", "weekly": "W", "monthly": "MS"}
    return mapping[window]


def _safe_auc(y_true: pd.Series, y_score: pd.Series) -> float:
    if y_true.nunique() < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _safe_ap(y_true: pd.Series, y_score: pd.Series) -> float:
    if y_true.nunique() < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def _pr_operating_points(y_true: pd.Series, y_score: pd.Series) -> tuple[float, float]:
    if y_true.nunique() < 2:
        return float("nan"), float("nan")

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    idx_50_recall = np.argmin(np.abs(recall - 0.5))
    p_at_50 = float(precision[idx_50_recall])

    high_precision = np.where(precision >= 0.8)[0]
    if len(high_precision) == 0:
        r_at_80 = float("nan")
    else:
        r_at_80 = float(np.max(recall[high_precision]))

    return p_at_50, r_at_80


def compute_window_metrics(df: pd.DataFrame, window: str = "weekly") -> pd.DataFrame:
    if window not in {"daily", "weekly", "monthly"}:
        raise ValueError("window must be one of: daily, weekly, monthly")

    rule = _window_to_rule(window)
    grouped = df.set_index("timestamp").groupby(pd.Grouper(freq=rule))

    metrics: list[WindowMetrics] = []
    for window_ts, block in grouped:
        if block.empty:
            continue

        p_at_50, r_at_80 = _pr_operating_points(block["y_true"], block["y_score"])
        residual = block["y_true"] - block["y_score"]

        metrics.append(
            WindowMetrics(
                window=str(window_ts.date()),
                samples=int(len(block)),
                positive_rate=float(block["y_true"].mean()),
                avg_confidence=float(block["y_score"].mean()),
                avg_positive_confidence=float(block.loc[block["y_true"] == 1, "y_score"].mean()),
                avg_negative_confidence=float(block.loc[block["y_true"] == 0, "y_score"].mean()),
                brier_score=float(np.mean(np.square(residual))),
                average_precision=_safe_ap(block["y_true"], block["y_score"]),
                auc=_safe_auc(block["y_true"], block["y_score"]),
                precision_at_50_recall=p_at_50,
                recall_at_80_precision=r_at_80,
            )
        )

    return pd.DataFrame(metrics)


def compute_population_stability_index(
    baseline_feature: pd.Series,
    comparison_feature: pd.Series,
    bins: int = 10,
) -> float:
    quantiles = np.linspace(0, 1, bins + 1)
    breaks = np.unique(np.quantile(baseline_feature, quantiles))
    if len(breaks) < 3:
        return 0.0

    baseline_counts, _ = np.histogram(baseline_feature, bins=breaks)
    compare_counts, _ = np.histogram(comparison_feature, bins=breaks)

    baseline_pct = np.maximum(baseline_counts / max(1, baseline_counts.sum()), 1e-6)
    compare_pct = np.maximum(compare_counts / max(1, compare_counts.sum()), 1e-6)

    psi = np.sum((compare_pct - baseline_pct) * np.log(compare_pct / baseline_pct))
    return float(psi)


def compute_drift_metrics(
    df: pd.DataFrame,
    feature: str,
    baseline_start: pd.Timestamp,
    baseline_end: pd.Timestamp,
    comparison_start: pd.Timestamp,
    comparison_end: pd.Timestamp,
) -> dict[str, float]:
    baseline = df[(df["timestamp"] >= baseline_start) & (df["timestamp"] <= baseline_end)][feature]
    comparison = df[(df["timestamp"] >= comparison_start) & (df["timestamp"] <= comparison_end)][feature]

    if baseline.empty or comparison.empty:
        return {"psi": float("nan"), "wasserstein": float("nan"), "mean_shift": float("nan")}

    return {
        "psi": compute_population_stability_index(baseline, comparison, bins=10),
        "wasserstein": float(wasserstein_distance(baseline, comparison)),
        "mean_shift": float(comparison.mean() - baseline.mean()),
    }
