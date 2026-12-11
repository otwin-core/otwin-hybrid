"""Load discharge observations for the two NASA Ames demo cells."""

from __future__ import annotations

import shutil
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat

# Mirror of the NASA Ames PCoE Battery Data Set by Saha and Goebel.
MIRROR = (
    "https://raw.githubusercontent.com/Tianyou-Bai/"
    "NASA_PCoE_Battery-Aging-Prediction-/560c2927a2d069b79911d78d7bead2d64ee6233c/"
    "Battery_Project/NASAdataset/"
)
DATA_DIR = Path("data/nasa")


@dataclass(frozen=True)
class Protocol:
    batch: str
    ambient_c: int
    discharge_a: float
    cutoff_v: float


PROTOCOLS = {
    "B0005": Protocol("BatteryAgingARC-FY08Q4", 24, 2.0, 2.7),
    "B0048": Protocol("BatteryAgingARC_45_46_47_48", 4, 1.0, 2.7),
}


@dataclass(frozen=True)
class CellSeries:
    cell: str
    protocol: Protocol
    cycle: np.ndarray
    soh: np.ndarray
    skipped: int


def download_cells(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for cell, protocol in PROTOCOLS.items():
        name = f"{cell}.mat"
        destination = directory / name
        if destination.exists():
            continue
        url = f"{MIRROR}{protocol.batch}/{name}"
        with urlopen(url, timeout=90) as response:
            with NamedTemporaryFile(dir=directory, delete=False) as pending:
                temp = Path(pending.name)
                try:
                    shutil.copyfileobj(response, pending)
                    pending.flush()
                    temp.replace(destination)
                finally:
                    temp.unlink(missing_ok=True)


def load_cell(path: Path) -> CellSeries:
    cell = path.stem
    protocol = PROTOCOLS[cell]
    records = loadmat(path, simplify_cells=True)[cell]["cycle"]
    cycles, capacity = [], []
    discharge_count = 0
    for record in records:
        if record["type"] != "discharge":
            continue
        discharge_count += 1
        value = float(record["data"]["Capacity"])
        if not np.isfinite(value) or value <= 0:
            continue
        if float(record["ambient_temperature"]) != protocol.ambient_c:
            raise ValueError(
                f"{cell}: unexpected ambient temperature at discharge {discharge_count}"
            )
        cycles.append(discharge_count)
        capacity.append(value)
    if len(capacity) < 10:
        raise ValueError(f"{cell}: fewer than ten valid discharges")
    return CellSeries(
        cell,
        protocol,
        np.asarray(cycles, dtype=float),
        np.asarray(capacity) / capacity[0],
        discharge_count - len(capacity),
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    download_cells(args.data_dir)
    for cell in PROTOCOLS:
        series = load_cell(args.data_dir / f"{cell}.mat")
        print(f"{cell}: {len(series.soh)} discharges, {series.skipped} skipped")


if __name__ == "__main__":
    main()
