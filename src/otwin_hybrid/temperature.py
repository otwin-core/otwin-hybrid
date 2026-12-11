"""Compare a warm-start forecast with recalibration on cold observations."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from .comparison import eol_cycle, fit_hybrid, fit_physics, predict_hybrid, rmse
from .nasa_data import CellSeries


@dataclass(frozen=True)
class Forecast:
    soh: np.ndarray
    rmse: float
    threshold_cycle: float | None
    cycle_error: float | None


@dataclass(frozen=True)
class Comparison:
    observed_count: int
    threshold_cycle: float | None
    threshold: float
    threshold_observed: bool
    transferred: Forecast
    calibrated: Forecast


def predict(source: CellSeries, count: int, future: np.ndarray) -> np.ndarray:
    n, soh = source.cycle[:count], source.soh[:count]
    c, z = fit_physics(n, soh)
    net = fit_hybrid(n, soh, c, z)
    return predict_hybrid(net, future, c, z)


def score(
    cell: CellSeries,
    count: int,
    threshold: float,
    truth: float | None,
    threshold_observed: bool,
    predictions: np.ndarray,
) -> Forecast:
    first_crossing = (
        eol_cycle(cell.cycle, np.concatenate((cell.soh[:count], predictions)), threshold)
        if not threshold_observed
        else None
    )
    return Forecast(
        soh=predictions,
        rmse=rmse(cell.soh[count:], predictions),
        threshold_cycle=first_crossing,
        cycle_error=(
            abs(first_crossing - truth)
            if first_crossing is not None and truth is not None
            else None
        ),
    )


def compare_at(
    cold: CellSeries,
    cold_count: int,
    threshold: float,
    transferred: np.ndarray,
) -> Comparison:
    future = cold.cycle[cold_count:]
    calibrated = predict(cold, cold_count, future)
    observed_crossing = eol_cycle(cold.cycle, cold.soh, threshold)
    threshold_observed = (
        observed_crossing is not None and observed_crossing <= cold.cycle[cold_count - 1]
    )
    return Comparison(
        observed_count=cold_count,
        threshold_cycle=observed_crossing,
        threshold=threshold,
        threshold_observed=threshold_observed,
        transferred=score(
            cold, cold_count, threshold, observed_crossing, threshold_observed, transferred
        ),
        calibrated=score(
            cold, cold_count, threshold, observed_crossing, threshold_observed, calibrated
        ),
    )


def replay(
    warm: CellSeries,
    cold: CellSeries,
    *,
    warm_fraction: float = 0.4,
    checkpoints: tuple[float, ...] = (0.15, 0.25, 0.4),
    threshold: float = 0.8,
) -> list[Comparison]:
    """Reveal cold observations in order while leaving the warm model fixed."""
    if not checkpoints or not all(
        0 < part < 1 for part in (*checkpoints, warm_fraction, threshold)
    ):
        raise ValueError("fractions and threshold must be between zero and one")
    warm_count = int(len(warm.cycle) * warm_fraction)
    cold_counts = [int(len(cold.cycle) * part) for part in checkpoints]
    if min(warm_count, *cold_counts) < 6:
        raise ValueError("each model needs at least six observations for calibration")
    if any(a >= b for a, b in pairwise(cold_counts)):
        raise ValueError("checkpoints must reveal new observations in ascending order")

    transferred = predict(warm, warm_count, cold.cycle)
    return [compare_at(cold, count, threshold, transferred[count:]) for count in cold_counts]
