"""The model used for fitting: one sensor's reading in, another sensor's reading out.

The recorded temperature in block 1 drives everything below it. Inputs that may be
fitted, or that carry uncertainty, are collected in `Inputs` so that estimation,
sensitivity and uncertainty all vary the same thing in the same way.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace

import numpy as np

from .boundary import Convection, History
from .config import Run
from .recording import Recording
from .sensors import first_order_lag
from .solver import driven_below, simulate


@dataclass(frozen=True)
class Inputs:
    """Unknown or uncertain inputs. Defaults mean 'as written in the case file'.

    `scale_*` multiply a material's value. "layer" is the test layer between the
    blocks and has no effect when there is none.
    """

    R: float  # resistance of each contact between the two sensors, m2 K/W
    h_loss: float  # one loss coefficient for the sides and the bottom, W/(m2 K)
    lag_difference: float = 0.0  # lag of the output sensor minus the driving one, s
    scale_k_block: float = 1.0
    scale_c_block: float = 1.0
    scale_k_layer: float = 1.0
    scale_c_layer: float = 1.0
    depth_shift_in: float = 0.0  # driving sensor sits this much deeper than stated, m
    depth_shift_out: float = 0.0  # same for the output sensor, m
    offset: float = 0.0  # output sensor reads this much too high, K
    gain: float = 1.0  # output sensor's change is multiplied by this
    warm_start: float = 0.0  # last block starts this much above the rest, K
    ambient_shift: float = 0.0  # room minus stated ambient, K
    scan_delay: float = 0.0  # output sensor is sampled this much later, s


INPUT_NAMES = tuple(f.name for f in fields(Inputs))


@dataclass(frozen=True)
class DrivenModel:
    """Predict sensor `output` from the recording of sensor `driver`."""

    run: Run
    driver: str
    output: str
    dt: float = 0.5
    _sensor: dict = field(init=False, repr=False)

    def __post_init__(self) -> None:
        by_name = {s.name: s for s in self.run.sensors}
        for name in (self.driver, self.output):
            if name not in by_name:
                raise ValueError(f"no sensor '{name}' in the case; found {sorted(by_name)}")
        object.__setattr__(self, "_sensor", by_name)

    def predict(self, data: Recording, x: Inputs) -> np.ndarray:
        """Output sensor's reading at data.times, given the driver's recording."""
        case = self.run.case
        din, dout = self._sensor[self.driver], self._sensor[self.output]
        block, last = din.layer, dout.layer
        stack = case.stack
        first = stack.index(block)

        layers = []
        for i, layer in enumerate(stack.layers):
            is_block = i <= first or layer.name == last
            sk, sc = ((x.scale_k_block, x.scale_c_block) if is_block
                      else (x.scale_k_layer, x.scale_c_layer))
            m = layer.material
            layers.append(replace(layer, material=replace(
                m, conductivity=m.conductivity * sk, specific_heat=m.specific_heat * sc)))
        R = [r if i < first else x.R for i, r in enumerate(stack.contact_resistance)]

        ambient = case.ambient + x.ambient_shift
        initial = {**case.initial, last: case.initial[last] + x.warm_start}
        t0 = data.times[0]
        drive = History(data.times - t0, data.channels[self.driver])
        changed = replace(
            case, stack=replace(stack, layers=tuple(layers), contact_resistance=tuple(R)),
            bottom=Convection(x.h_loss, ambient), side_h=x.h_loss, ambient=ambient, initial=initial)
        driven = driven_below(changed, block, din.depth + x.depth_shift_in, drive)

        end = data.times[-1] - t0
        solution = simulate(driven, end, end / np.ceil(end / self.dt - 1e-9))
        local = solution.temperature(last, dout.depth + x.depth_shift_out)
        # Only the difference in lag matters. If the driving sensor is the slower one,
        # the prediction already carries too much lag. Inverting tau dTm/dt + Tm = T
        # takes it out again, which is safe here because the stack has smoothed the
        # signal. The recording itself is never filtered: smoothing its noise would
        # shrink the residual and pull the fit towards a false lag.
        if x.lag_difference >= 0:
            reading = first_order_lag(solution.times, local, x.lag_difference)
        else:
            reading = local - x.lag_difference * np.gradient(local, solution.times)
        start = initial[last]
        reading = start + x.gain * (reading - start) + x.offset
        at = np.minimum(data.times - t0 + x.scan_delay, end)
        return np.interp(at, solution.times, reading)

    def residual(self, data: Recording, x: Inputs) -> np.ndarray:
        """Predicted minus recorded, K."""
        return self.predict(data, x) - data.channels[self.output]
