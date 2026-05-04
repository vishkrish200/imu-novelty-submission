from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def summarize_trace(
    samples: np.ndarray,
    *,
    timestamps: np.ndarray | None,
    quality: Mapping[str, float],
    sample_rate: float,
) -> dict[str, Any]:
    values = np.asarray(samples, dtype=float)
    acc = values[:, :3]
    gyro = values[:, 3:6]
    acc_norm = np.linalg.norm(acc, axis=1)
    gyro_norm = np.linalg.norm(gyro, axis=1)
    acc_diff = np.diff(acc, axis=0, prepend=acc[:1])
    gyro_diff = np.diff(gyro, axis=0, prepend=gyro[:1])
    acc_jerk = np.linalg.norm(acc_diff, axis=1) * sample_rate
    gyro_jerk = np.linalg.norm(gyro_diff, axis=1) * sample_rate
    flags = trace_flags(quality, acc_norm=acc_norm, gyro_norm=gyro_norm, acc_jerk=acc_jerk, gyro_jerk=gyro_jerk)
    verdict = trace_verdict(flags)
    return {
        "n_samples": int(values.shape[0]),
        "duration_sec": float(values.shape[0] / sample_rate),
        "acc_norm_mean": _nan_stat(acc_norm, "mean"),
        "acc_norm_p95": _nan_stat(acc_norm, "p95"),
        "gyro_norm_mean": _nan_stat(gyro_norm, "mean"),
        "gyro_norm_p95": _nan_stat(gyro_norm, "p95"),
        "acc_jerk_p95": _nan_stat(acc_jerk, "p95"),
        "gyro_jerk_p95": _nan_stat(gyro_jerk, "p95"),
        "axis_std_min": float(np.nanmin(np.nanstd(values[:, :6], axis=0))),
        "axis_std_max": float(np.nanmax(np.nanstd(values[:, :6], axis=0))),
        "periodicity_acc_norm": _dominant_periodicity(acc_norm, sample_rate=sample_rate),
        "periodicity_gyro_norm": _dominant_periodicity(gyro_norm, sample_rate=sample_rate),
        "flags": flags,
        "verdict": verdict,
    }


def trace_flags(
    quality: Mapping[str, float],
    *,
    acc_norm: np.ndarray,
    gyro_norm: np.ndarray,
    acc_jerk: np.ndarray,
    gyro_jerk: np.ndarray,
) -> list[str]:
    flags: list[str] = []
    if float(quality.get("quality_score", 1.0)) < 0.85:
        flags.append("low_quality_score")
    if float(quality.get("stationary_fraction", 0.0)) > 0.90:
        flags.append("mostly_stationary")
    if float(quality.get("max_abs_value", 0.0)) > 60.0:
        flags.append("physical_abs_value_outlier")
    if float(quality.get("spike_rate", 0.0)) > 0.02 or float(quality.get("extreme_value_fraction", 0.0)) > 0.0:
        flags.append("spiky_or_extreme")
    if float(quality.get("flatline_fraction", 0.0)) > 0.20 or float(quality.get("missing_rate", 0.0)) > 0.0:
        flags.append("flatline_or_missing")
    if float(quality.get("axis_imbalance", 1.0)) > 25.0:
        flags.append("axis_imbalance")
    if float(quality.get("timestamp_jitter_fraction", 0.0)) > 0.10 or float(quality.get("repeated_timestamp_fraction", 0.0)) > 0.01:
        flags.append("timestamp_irregularity")
    if _nan_stat(gyro_norm, "p95") < 0.02 and _nan_stat(acc_jerk, "p95") < 1.0:
        flags.append("low_motion_energy")
    if _nan_stat(gyro_jerk, "p95") > 25.0 or _nan_stat(acc_jerk, "p95") > 250.0:
        flags.append("high_jerk")
    return flags or ["clean_motion"]


def trace_verdict(flags: Sequence[str]) -> str:
    flag_set = set(flags)
    artifact_flags = {
        "low_quality_score",
        "physical_abs_value_outlier",
        "spiky_or_extreme",
        "flatline_or_missing",
        "axis_imbalance",
        "timestamp_irregularity",
    }
    if flag_set & artifact_flags:
        return "likely_artifact"
    if "mostly_stationary" in flag_set or "low_motion_energy" in flag_set:
        return "mostly_stationary"
    return "plausible_motion"


def _dominant_periodicity(values: np.ndarray, *, sample_rate: float) -> dict[str, float]:
    x = np.asarray(values, dtype=float)
    if len(x) < int(sample_rate * 4):
        return {"period_sec": 0.0, "strength": 0.0}
    x = x - float(np.nanmean(x))
    norm = float(np.linalg.norm(x))
    if not np.isfinite(norm) or norm <= 1.0e-8:
        return {"period_sec": 0.0, "strength": 0.0}
    x = x / norm
    min_lag = max(1, int(0.35 * sample_rate))
    max_lag = min(len(x) - 1, int(3.0 * sample_rate))
    if max_lag <= min_lag:
        return {"period_sec": 0.0, "strength": 0.0}
    corrs = [float(np.dot(x[:-lag], x[lag:])) for lag in range(min_lag, max_lag + 1)]
    best_offset = int(np.argmax(corrs))
    best_lag = min_lag + best_offset
    return {"period_sec": float(best_lag / sample_rate), "strength": float(corrs[best_offset])}


def _nan_stat(values: np.ndarray, stat: str) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0 or not np.any(np.isfinite(arr)):
        return 0.0
    if stat == "mean":
        return float(np.nanmean(arr))
    if stat == "p95":
        return float(np.nanpercentile(arr, 95))
    raise ValueError(f"Unsupported stat: {stat}")

