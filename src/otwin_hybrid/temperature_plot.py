"""Small charts for the local temperature replay."""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from .nasa_data import CellSeries
from .temperature import Comparison


def plot_uri(cell: CellSeries, comparison: Comparison, *, reveal: bool) -> str:
    cut = comparison.observed_count
    n, soh = cell.cycle, cell.soh
    future = n[cut:]
    fig, axis = plt.subplots(figsize=(11, 4), layout="constrained")
    fig.patch.set_facecolor("#f8f9fc")
    axis.set_facecolor("#f8f9fc")
    axis.axvspan(n[0], n[cut - 1], color="#e5edf8", zorder=0)
    axis.axvline(n[cut - 1], color="#8295ad", linewidth=1)
    axis.axhline(
        comparison.threshold,
        color="#526279",
        linestyle=":",
        label=f"Порог {comparison.threshold:.0%}",
    )
    axis.plot(n[:cut], soh[:cut], color="#112642", linewidth=2, label="Полученные замеры")
    axis.plot(future, comparison.transferred.soh, "--", color="#a15529", label="Перенос с 24 °C")
    axis.plot(future, comparison.calibrated.soh, color="#245797", label="Настройка при 4 °C")
    if reveal:
        axis.plot(future, soh[cut:], "k.", markersize=3, label="Контрольный ряд")
    axis.set(xlabel="Цикл разряда", ylabel="SoH", xlim=(n[0], n[-1]))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.grid(axis="y", alpha=0.2)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="best", ncols=2, frameon=False, fontsize=9)
    with BytesIO() as data:
        fig.savefig(data, format="svg")
        encoded = b64encode(data.getvalue()).decode("ascii")
    plt.close(fig)
    return "data:image/svg+xml;base64," + encoded
