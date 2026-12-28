"""Recorded runs: one CSV per run, elapsed time in seconds, one column per sensor.

A file made from a model must say so in its first line. The label is read back
and carried along, so synthetic data cannot quietly pass as a measurement.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

SYNTHETIC_LABEL = "# SYNTHETIC DATA, computed from a model. Not a measurement."


@dataclass(frozen=True)
class Recording:
    times: np.ndarray  # s
    channels: dict[str, np.ndarray]  # deg C
    synthetic: bool

    def __post_init__(self) -> None:
        if not (np.diff(self.times) > 0).all():
            raise ValueError("recording times must strictly increase")
        for name, values in self.channels.items():
            if values.shape != self.times.shape:
                raise ValueError(f"channel {name}: wrong length")
            if not np.isfinite(values).all():
                raise ValueError(
                    f"channel {name} has {int((~np.isfinite(values)).sum())} missing samples; "
                    "decide how to treat them before fitting"
                )

    def corrected(self, offsets: dict[str, float]) -> Recording:
        """Subtract sensor offsets found in the bath or the overnight null test.

        Do not use the pre-contact average of the run itself: that would hide a
        stack that did not start uniform.
        """
        unknown = offsets.keys() - self.channels.keys()
        if unknown:
            raise ValueError(f"no channel for offsets {sorted(unknown)}")
        return replace(self, channels={
            n: v - offsets.get(n, 0.0) for n, v in self.channels.items()})

    def between(self, start: float, end: float) -> Recording:
        keep = (self.times >= start) & (self.times <= end)
        return replace(self, times=self.times[keep],
                       channels={n: v[keep] for n, v in self.channels.items()})

    def save(self, path: str | Path) -> None:
        with open(path, "w", newline="") as f:
            if self.synthetic:
                f.write(SYNTHETIC_LABEL + "\n")
            w = csv.writer(f)
            w.writerow(["time_s", *self.channels])
            for row in np.column_stack([self.times, *self.channels.values()]):
                w.writerow([f"{v:.4f}" for v in row])


def load_recording(path: str | Path, only: tuple[str, ...] | None = None) -> Recording:
    """Blank cells become missing values, which Recording then refuses by name.

    `only` names the channels to read. The others are never converted to numbers,
    so an analysis that must stay blind to them cannot use them by accident.
    """
    with open(path, newline="") as f:
        first = f.readline()
        synthetic = "SYNTHETIC" in first or "SIMULATION" in first
        if not first.startswith("#"):
            f.seek(0)
        rows = list(csv.reader(line for line in f if not line.startswith("#")))
    header, body = rows[0], rows[1:]
    if header[0] != "time_s":
        raise ValueError(f"{path}: the first column must be time_s, found {header[0]!r}")
    if any(len(r) != len(header) for r in body):
        raise ValueError(f"{path}: some rows have the wrong number of columns")
    wanted = header[1:] if only is None else list(only)
    absent = [n for n in wanted if n not in header]
    if absent:
        raise ValueError(f"{path}: no channel {absent}; found {header[1:]}")

    def column(name: str) -> np.ndarray:
        i = header.index(name)
        return np.array([float(r[i]) if r[i].strip() else np.nan for r in body])

    return Recording(column("time_s"), {n: column(n) for n in wanted}, synthetic)
