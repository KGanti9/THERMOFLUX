"""Geometry: layers, the contact resistances between them, and the mesh.

Position x is measured downward from the top face of the stack.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .materials import Material


@dataclass(frozen=True)
class Layer:
    name: str
    material: Material
    thickness: float  # m
    cells: int = 20

    def __post_init__(self) -> None:
        if not self.thickness > 0:
            raise ValueError(f"layer '{self.name}': thickness must be positive")
        if self.cells < 2:
            raise ValueError(f"layer '{self.name}': at least 2 cells are needed")


@dataclass(frozen=True)
class Mesh:
    centres: np.ndarray  # x of each cell centre, m
    widths: np.ndarray  # m
    conductivity: np.ndarray  # W/(m K)
    heat_capacity: np.ndarray  # rho*cp, J/(m3 K)
    layer: np.ndarray  # index of the layer that owns each cell


@dataclass(frozen=True)
class Stack:
    """Layers from top to bottom.

    contact_resistance[i] is R = 1/h_c in m2 K/W between layer i and layer i+1.
    There is no default: perfect contact has to be written down as 0.
    """

    layers: tuple[Layer, ...]
    contact_resistance: tuple[float, ...]
    area: float = 1.0  # cross-section, m2
    perimeter: float = 0.0  # of the cross-section, m; only used for side loss

    def __post_init__(self) -> None:
        object.__setattr__(self, "layers", tuple(self.layers))
        object.__setattr__(self, "contact_resistance", tuple(self.contact_resistance))
        if not self.layers:
            raise ValueError("a stack needs at least one layer")
        if len(self.contact_resistance) != len(self.layers) - 1:
            raise ValueError(
                f"{len(self.layers)} layers need {len(self.layers) - 1} contact "
                f"resistances, got {len(self.contact_resistance)}"
            )
        if not all(np.isfinite(r) and r >= 0 for r in self.contact_resistance):
            raise ValueError("contact resistances must be finite and not negative")
        names = [layer.name for layer in self.layers]
        if len(set(names)) != len(names):
            raise ValueError("layer names must be unique")
        if not self.area > 0 or self.perimeter < 0:
            raise ValueError("area must be positive and perimeter not negative")

    def index(self, name: str) -> int:
        for i, layer in enumerate(self.layers):
            if layer.name == name:
                return i
        raise ValueError(f"no layer '{name}'; layers are {[l.name for l in self.layers]}")

    @property
    def faces(self) -> np.ndarray:
        """x of the top face, every interface and the bottom face."""
        return np.concatenate([[0.0], np.cumsum([l.thickness for l in self.layers])])

    def mesh(self) -> Mesh:
        """Equal cells within each layer. Cell edges always land on interfaces."""
        widths, k, c, owner = [], [], [], []
        for i, layer in enumerate(self.layers):
            n = layer.cells
            widths += [layer.thickness / n] * n
            k += [layer.material.conductivity] * n
            c += [layer.material.heat_capacity] * n
            owner += [i] * n
        w = np.array(widths)
        return Mesh(np.cumsum(w) - w / 2, w, np.array(k), np.array(c), np.array(owner))

    def refined(self, factor: int) -> Stack:
        """The same stack with `factor` times as many cells in every layer."""
        return replace(
            self, layers=tuple(replace(l, cells=l.cells * factor) for l in self.layers)
        )

    def below(self, layer_name: str, depth: float) -> Stack:
        """The part of the stack below a plane `depth` metres into a layer.

        Used when the measured temperature at that plane drives the model.
        """
        i = self.index(layer_name)
        cut = self.layers[i]
        if not 0 <= depth < cut.thickness:
            raise ValueError(f"depth {depth} m is outside layer '{layer_name}'")
        remaining = cut.thickness - depth
        cells = max(2, int(np.ceil(cut.cells * remaining / cut.thickness - 1e-9)))
        return replace(
            self,
            layers=(replace(cut, thickness=remaining, cells=cells),) + self.layers[i + 1 :],
            contact_resistance=self.contact_resistance[i:],
        )
