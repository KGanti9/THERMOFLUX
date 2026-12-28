from pathlib import Path

import pytest

from thermoflux import load_run
from thermoflux.reference import ExactStack

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def planned():
    return load_run(ROOT / "simulations" / "planned_steel_6mm.toml")


def exact_of(case):
    """Exact solution of a case with convection at both ends and constant ambient."""
    st, Ta = case.stack, case.ambient
    layers = [(l.material.conductivity, l.material.heat_capacity, l.thickness,
               case.initial[l.name] - Ta) for l in st.layers]
    return ExactStack(layers, list(st.contact_resistance),
                      case.side_h * st.perimeter / st.area,
                      ("convection", case.top.h), case.bottom.h)
