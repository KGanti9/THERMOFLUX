"""Material properties, each with a traceable source."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Material:
    """Constant properties in SI units."""

    name: str
    density: float  # kg/m3
    specific_heat: float  # J/(kg K)
    conductivity: float  # W/(m K)
    source: str = "unspecified"
    basis: str = "unspecified"  # "published" or "measured" in the property file
    valid_range_C: tuple[float, float] | None = None
    relative_uncertainty: dict[str, float] = field(default_factory=dict)
    note: str = ""

    def __post_init__(self) -> None:
        for label in ("density", "specific_heat", "conductivity"):
            if not getattr(self, label) > 0:
                raise ValueError(f"{self.name}: {label} must be positive")

    @property
    def heat_capacity(self) -> float:
        """Volumetric heat capacity rho*cp, J/(m3 K)."""
        return self.density * self.specific_heat

    @property
    def diffusivity(self) -> float:
        """k/(rho*cp), m2/s."""
        return self.conductivity / self.heat_capacity


def load_materials(path: str | Path) -> dict[str, Material]:
    """Read a property file. A material without a source or basis is refused."""
    with open(path, "rb") as f:
        entries = tomllib.load(f)
    materials = {}
    for key, e in entries.items():
        if not e.get("source"):
            raise ValueError(f"material '{key}' has no source")
        if e.get("basis") not in ("published", "measured"):
            raise ValueError(f"material '{key}': basis must be 'published' or 'measured'")
        materials[key] = Material(
            name=e["name"],
            density=e["density_kg_m3"],
            specific_heat=e["specific_heat_J_kgK"],
            conductivity=e["conductivity_W_mK"],
            source=e["source"],
            basis=e["basis"],
            valid_range_C=tuple(e["valid_range_C"]),
            relative_uncertainty=e.get("relative_uncertainty", {}),
            note=e.get("note", ""),
        )
    return materials
