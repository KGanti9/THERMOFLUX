"""Transient 1-D conduction in layered stacks with contact resistance and sensor lag."""
from .boundary import Convection, FixedTemperature, HeatFlux, History
from .config import Run, load_history, load_run
from .materials import Material, load_materials
from .sensors import Sensor, estimate_numerical_error, first_order_lag
from .solver import Case, Solution, driven_below, overshoot, simulate
from .stack import Layer, Stack

__all__ = [
    "Case", "Convection", "FixedTemperature", "HeatFlux", "History", "Layer", "Material",
    "Run", "Sensor", "Solution", "Stack", "driven_below", "estimate_numerical_error",
    "first_order_lag", "load_history", "load_materials", "load_run", "overshoot", "simulate",
]
