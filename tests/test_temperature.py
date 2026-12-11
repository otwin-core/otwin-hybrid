from pathlib import Path

import numpy as np
import pytest

from otwin_hybrid import nasa_data
from otwin_hybrid.nasa_data import PROTOCOLS, CellSeries
from otwin_hybrid.temperature import replay


def discharge(capacity: float, ambient: int = 4) -> dict:
    return {"type": "discharge", "ambient_temperature": ambient, "data": {"Capacity": capacity}}


def test_loader_keeps_discharge_numbers(monkeypatch):
    records = [{"type": "charge"}, discharge(1.7), discharge(0)]
    records.extend(discharge(1.5) for _ in range(10))
    monkeypatch.setattr(nasa_data, "loadmat", lambda *args, **kwargs: {"B0048": {"cycle": records}})

    series = nasa_data.load_cell(Path("B0048.mat"))

    np.testing.assert_array_equal(series.cycle[:3], [1, 3, 4])
    assert series.soh[0] == 1
    assert series.skipped == 1
    assert series.protocol.ambient_c == 4


def make_series(cell: str, soh: np.ndarray) -> CellSeries:
    return CellSeries(cell, PROTOCOLS[cell], np.arange(1, len(soh) + 1, dtype=float), soh, 0)


def test_control_values_do_not_change_forecasts():
    warm = make_series("B0005", np.linspace(1, 0.79, 40))
    original = np.linspace(1, 0.66, 40)
    changed = original.copy()
    changed[16:] -= 0.07

    [first] = replay(warm, make_series("B0048", original), checkpoints=(0.4,))
    [second] = replay(warm, make_series("B0048", changed), checkpoints=(0.4,))

    np.testing.assert_allclose(first.calibrated.soh, second.calibrated.soh)
    np.testing.assert_allclose(first.transferred.soh, second.transferred.soh)
    assert first.calibrated.rmse != second.calibrated.rmse


def test_replay_holds_warm_model_fixed_and_excludes_past_threshold():
    warm = make_series("B0005", np.linspace(1, 0.79, 40))
    cold = make_series("B0048", np.linspace(1, 0.65, 40))

    before, after = replay(warm, cold, checkpoints=(0.3, 0.7))

    np.testing.assert_allclose(before.transferred.soh[16:], after.transferred.soh)
    assert not before.threshold_observed
    assert after.threshold_observed
    assert after.calibrated.threshold_cycle is None
    assert after.calibrated.cycle_error is None


def test_checkpoints_must_reveal_new_observations():
    warm = make_series("B0005", np.linspace(1, 0.79, 40))
    cold = make_series("B0048", np.linspace(1, 0.65, 40))

    with pytest.raises(ValueError, match="ascending"):
        replay(warm, cold, checkpoints=(0.30, 0.31))
