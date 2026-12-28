"""Numerical verification: is the solver solving its equations correctly?

    python scripts/verify.py        (writes results/verification.json and figures 1 to 3)

This says nothing about whether the equations describe a real stack.
"""
import logging
import sys
from dataclasses import replace

import numpy as np
from common import AQUA, BLUE, MUTED, ORANGE, PLANNED, ROOT, plt, save_figure, save_result

sys.path.insert(0, str(ROOT / "tests"))
from conftest import exact_of  # noqa: E402

from thermoflux import Stack, estimate_numerical_error, load_run, simulate  # noqa: E402

logging.disable(logging.WARNING)
run = load_run(PLANNED)
case, sensors = run.case, run.sensors
T_END = 120.0
t_check = np.unique(np.round(np.geomspace(0.5, T_END, 60) * 2) / 2)
exact = {s.name: case.ambient + exact_of(case).temperature(
    t_check, case.stack.index(s.layer), s.depth, s.time_constant) for s in sensors}


def with_cells(per_block):
    """Same cell size ratio everywhere: steel gets 5 cells for every 4 in a block."""
    cells = [per_block, per_block, per_block * 5 // 4, per_block]
    layers = [replace(l, cells=n) for l, n in zip(case.stack.layers, cells)]
    return replace(case, stack=replace(case.stack, layers=tuple(layers)))


def readings(c, dt, t=t_check, method="tr-bdf2"):
    s = simulate(c, T_END, dt, method)
    i = np.rint(t / dt).astype(int)
    return {q.name: q.read(s)[i] for q in sensors}, s


def worst(a, b):
    return {k: float(np.abs(a[k] - b[k]).max()) for k in a}


def orders(rows, key):
    e = np.array([r[key] for r in rows])
    return list(np.log2(e[:-1] / e[1:]))


out = {"note": "Largest error over 0.5 to 120 s after contact, in K. Numerical error only."}

# 1. Mesh refinement against the exact solution, with a time step too small to matter.
cells = [4, 8, 16, 32, 64]
space = [{"cells_per_block": n, **worst(readings(with_cells(n), 0.02)[0], exact)} for n in cells]
out["mesh"] = {"dt_s": 0.02, "rows": space, "order_T1": orders(space, "T1"), "order_T2": orders(space, "T2")}

# 2. Step refinement on one mesh, against a very small step on that same mesh.
steps = [1.0, 0.5, 0.25, 0.125]
t_whole = np.unique(np.round(t_check[t_check >= 1]))  # times every step size lands on
finest, _ = readings(case, 1 / 128, t_whole)
out["time_step"] = {"reference_dt_s": 1 / 128, "times": "whole seconds from 1 s", "rows": {}}
for m in ("tr-bdf2", "crank-nicolson", "backward-euler"):
    rows = [{"dt_s": dt, **worst(readings(case, dt, t_whole, m)[0], finest)} for dt in steps]
    out["time_step"]["rows"][m] = {"rows": rows, "order_T1": orders(rows, "T1"), "order_T2": orders(rows, "T2")}

# 3. Ringing. A nearly perfect contact makes the shock at contact severe.
shock = replace(with_cells(64), stack=replace(with_cells(64).stack, contact_resistance=(1e-6, 3e-4, 3e-4)))
ring = {m: simulate(shock, 20, 0.5, m) for m in ("tr-bdf2", "crank-nicolson")}
smooth = simulate(shock, 20, 0.01)

# 4. Energy, over the full 20 minutes, and 5. the built-in error estimate.
full = simulate(case, run.t_end, run.dt)
moved = np.abs(full.heat_in).max()
out["energy"] = {
    "largest_residual_J_m2": np.abs(full.energy_residual).max(),
    "largest_heat_through_a_boundary_J_m2": moved,
    "relative": np.abs(full.energy_residual).max() / moved,
    "heat_lost_at_1200s_J": dict(zip(("top", "bottom", "sides"), full.heat_in[-1] * case.stack.area)),
}
out["chosen_settings"] = {
    "cells": [l.cells for l in case.stack.layers], "dt_s": run.dt,
    "true_error_K": worst(readings(case, run.dt)[0], exact),
    "estimated_error_K": estimate_numerical_error(case, sensors, T_END, run.dt),
}
save_result("verification", out)

# ---- figures
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for name, colour, mark in (("T1", BLUE, "o"), ("T2", ORANGE, "s")):
    ax[0].loglog(cells, [r[name] for r in space], mark + "-", color=colour, label=name)
guide = np.array([cells[0], cells[-1]], float)
ax[0].loglog(guide, 0.6 * space[0]["T2"] * (guide / guide[0]) ** -2.0, "--", color=MUTED, lw=1.2, label="slope 2")
ax[0].set_xticks(cells, cells); ax[0].minorticks_off()
ax[0].set(xlabel="Cells per 12.7 mm block", ylabel="Largest error (K)", title="Mesh, against the exact solution")
ax[0].legend()
for m, colour, mark in (("backward-euler", AQUA, "^"), ("crank-nicolson", ORANGE, "s"), ("tr-bdf2", BLUE, "o")):
    ax[1].loglog(steps, [r["T2"] for r in out["time_step"]["rows"][m]["rows"]], mark + "-", color=colour, label=m)
ax[1].set_xticks(steps, steps); ax[1].minorticks_off()
ax[1].set(xlabel="Time step (s)", ylabel="Largest error at T2 (K)", title="Time step, against a very small step")
ax[1].legend()
fig.tight_layout(); save_figure(fig, "fig1_convergence")

fig, ax = plt.subplots(figsize=(6.5, 3.6))
cell = 63  # last cell of the source block, touching the contact
ax.plot(ring["crank-nicolson"].times, ring["crank-nicolson"].T[:, cell], "s-", color=ORANGE, ms=4, lw=1.3, label="Crank-Nicolson, 0.5 s step")
ax.plot(ring["tr-bdf2"].times, ring["tr-bdf2"].T[:, cell], "o-", color=BLUE, ms=4, lw=1.3, label="TR-BDF2, 0.5 s step")
ax.plot(smooth.times[1:], smooth.T[1:, cell], color=MUTED, lw=1.2, label="TR-BDF2, 0.01 s step")
ax.set(xlabel="Time since contact (s)", ylabel="Temperature (°C)", title="Source-block cell at a near-perfect contact")
ax.set_ylim(20, 52); ax.legend(loc="upper right"); save_figure(fig, "fig2_ringing")

fig, ax = plt.subplots(figsize=(6.5, 3.6))
for q, colour in zip(sensors, (BLUE, ORANGE)):
    i = np.rint(t_check / run.dt).astype(int)
    ax.semilogx(t_check, 1000 * (q.read(full)[i] - exact[q.name]), "o-", ms=4, lw=1.3, color=colour, label=q.name)
ax.axhline(0, color=MUTED, lw=1)
ax.set(xlabel="Time since contact (s)", ylabel="Solver minus exact (mK)", title="Planned stack at its chosen mesh and step")
ax.legend(); save_figure(fig, "fig3_error_history")

print("mesh:", *(f"{r['cells_per_block']}: T1 {r['T1']:.1e} T2 {r['T2']:.1e}" for r in space), sep="\n  ")
print("orders", np.round(out["mesh"]["order_T1"], 2), np.round(out["mesh"]["order_T2"], 2))
for m, d in out["time_step"]["rows"].items():
    print(m, [f"{r['T1']:.1e}/{r['T2']:.1e}" for r in d["rows"]], np.round(d["order_T1"], 2), np.round(d["order_T2"], 2))
print(out["energy"], out["chosen_settings"], sep="\n")
