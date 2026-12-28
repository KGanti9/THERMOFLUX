"""Read a run from a TOML file. Units are part of every key name."""
from __future__ import annotations

import csv
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .boundary import Boundary, Convection, FixedTemperature, HeatFlux, History
from .materials import load_materials
from .sensors import Sensor
from .solver import Case
from .stack import Layer, Stack


@dataclass(frozen=True)
class Run:
    title: str
    case: Case
    sensors: list[Sensor]
    t_end: float
    dt: float


def load_history(path: str | Path, time_column: str, value_column: str) -> History:
    """Read two named columns of a CSV. Gaps are an error, never filled in."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    if not rows:
        raise ValueError(f"{path}: no data rows")
    for column in (time_column, value_column):
        if column not in rows[0]:
            raise ValueError(f"{path}: no column '{column}'; found {list(rows[0])}")
    try:
        return History(
            [float(r[time_column]) for r in rows], [float(r[value_column]) for r in rows]
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def load_run(path: str | Path) -> Run:
    path = Path(path)
    with open(path, "rb") as f:
        c = tomllib.load(f)
    _keys(c, "the file", required={"title", "materials_file", "specimen", "layers", "ambient_C",
                                   "side_h_W_m2K", "top", "bottom", "sensors", "time"},
          optional={"contacts"})
    library = load_materials(path.parent / c["materials_file"])

    layers, initial = [], {}
    for e in c["layers"]:
        _keys(e, "a layer", {"name", "material", "thickness_m", "cells", "initial_C"})
        if e["material"] not in library:
            raise ValueError(f"unknown material '{e['material']}'; known: {sorted(library)}")
        layers.append(Layer(e["name"], library[e["material"]], e["thickness_m"], e["cells"]))
        initial[e["name"]] = e["initial_C"]

    # Contacts are matched by name, so reordering layers cannot silently shift them.
    contacts = {}
    for e in c.get("contacts", []):
        _keys(e, "a contact", {"between", "resistance_m2K_W", "basis"})
        pair = tuple(e["between"])
        if pair in contacts:
            raise ValueError(f"contact {pair} is given twice")
        contacts[pair] = e["resistance_m2K_W"]
    pairs = [(a.name, b.name) for a, b in zip(layers, layers[1:])]
    if set(pairs) != set(contacts):
        raise ValueError(f"contacts must be given for exactly {pairs}, got {list(contacts)}")

    _keys(c["specimen"], "specimen", {"width_m", "depth_m"})
    w, d = c["specimen"]["width_m"], c["specimen"]["depth_m"]
    stack = Stack(layers, [contacts[p] for p in pairs], area=w * d, perimeter=2 * (w + d))

    ambient = c["ambient_C"]
    case = Case(stack, _boundary(c["top"], ambient), _boundary(c["bottom"], ambient),
                initial, c["side_h_W_m2K"], ambient)

    sensors = []
    for e in c["sensors"]:
        _keys(e, "a sensor", {"name", "layer", "depth_m", "time_constant_s"})
        sensor = Sensor(e["name"], e["layer"], e["depth_m"], e["time_constant_s"])
        thickness = stack.layers[stack.index(sensor.layer)].thickness
        if not 0 <= sensor.depth <= thickness:
            raise ValueError(f"sensor '{sensor.name}' lies outside layer '{sensor.layer}'")
        sensors.append(sensor)

    _keys(c["time"], "time", {"end_s", "step_s"})
    return Run(c["title"], case, sensors, c["time"]["end_s"], c["time"]["step_s"])


def _boundary(e: dict, ambient: float) -> Boundary:
    kind = e.get("type")
    if kind == "convection":
        _keys(e, "a convection boundary", {"type", "h_W_m2K"})
        return Convection(e["h_W_m2K"], ambient)
    if kind == "temperature":
        _keys(e, "a temperature boundary", {"type", "temperature_C"})
        return FixedTemperature(e["temperature_C"])
    if kind == "flux":
        _keys(e, "a flux boundary", {"type", "into_stack_W_m2"})
        return HeatFlux(e["into_stack_W_m2"])
    raise ValueError(f"boundary type must be convection, temperature or flux, not {kind!r}")


def _keys(entry: dict, where: str, required: set, optional: set = frozenset()) -> None:
    """Catch typing mistakes: a misspelt key must not be ignored."""
    missing, unknown = required - entry.keys(), entry.keys() - required - optional
    if missing or unknown:
        raise ValueError(f"{where}: missing {sorted(missing)}, unknown {sorted(unknown)}")
