"""Compare a warm-start forecast with recalibration on cold observations."""

from __future__ import annotations

from dataclasses import dataclass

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
    predictions: np.ndarray,
) -> Forecast:
    first_crossing = (
        eol_cycle(cell.cycle, np.concatenate((cell.soh[:count], predictions)), threshold)
        if truth is not None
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


def compare(
    warm: CellSeries,
    cold: CellSeries,
    *,
    warm_fraction: float = 0.4,
    cold_fraction: float = 0.4,
    threshold: float = 0.8,
) -> Comparison:
    """Fit on two prefixes and compare on the same cold holdout."""
    if not 0 < warm_fraction < 1 or not 0 < cold_fraction < 1 or not 0 < threshold < 1:
        raise ValueError("fractions and threshold must be between zero and one")
    warm_count = int(len(warm.cycle) * warm_fraction)
    cold_count = int(len(cold.cycle) * cold_fraction)
    if min(warm_count, cold_count) < 6:
        raise ValueError("each model needs at least six observations for calibration")

    future = cold.cycle[cold_count:]
    transferred = predict(warm, warm_count, future)
    calibrated = predict(cold, cold_count, future)
    observed_crossing = eol_cycle(cold.cycle, cold.soh, threshold)
    threshold_observed = (
        observed_crossing is not None and observed_crossing <= cold.cycle[cold_count - 1]
    )
    truth = None if threshold_observed else observed_crossing
    return Comparison(
        observed_count=cold_count,
        threshold_cycle=observed_crossing,
        threshold_observed=threshold_observed,
        transferred=score(cold, cold_count, threshold, truth, transferred),
        calibrated=score(cold, cold_count, threshold, truth, calibrated),
    )
