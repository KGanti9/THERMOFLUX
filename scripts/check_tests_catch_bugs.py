"""Do the tests notice a wrong solver? Plant one bug at a time in a temporary copy.

    python scripts/check_tests_catch_bugs.py

The regression test is left out, because it would catch any change at all. What
matters is whether the physics and exact-solution tests catch the bug.
"""
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUGS = [
    ("(no bug: the tests must pass)", "solver.py", "half[:-1] + contact + half[1:]", "half[:-1] + contact + half[1:]"),
    ("contact resistance ignored", "solver.py", "half[:-1] + contact + half[1:]", "half[:-1] + half[1:]"),
    ("one half cell missing at a contact", "solver.py", "half[:-1] + contact + half[1:]", "half[:-1] + contact"),
    ("full cell used at the end faces", "solver.py", "half = m.widths / (2 * m.conductivity)\n",
     "half = m.widths / (2 * m.conductivity)\n        half[0] *= 2\n"),
    ("side loss uses area, not perimeter", "solver.py", "case.side_h * case.stack.perimeter /", "case.side_h * case.stack.area /"),
    ("film resistance without the half cell", "solver.py", "h / (1 + h * self.half_cell)", "h + 0"),
    ("wrong TR-BDF2 split point", "solver.py", "_g = 2 - np.sqrt(2)", "_g = 0.5"),
    ("second stage forced at the wrong time", "solver.py", "times[:-1, None] + np.array(scheme.c) * dt", "times[:-1, None] + 0 * np.array(scheme.c) * dt"),
    ("heat tally drops the sides", "solver.py", "self.side.sum() * source[..., 2] - T @ self.side", "0 * source[..., 2]"),
    ("probe reads the nearest cell only", "solver.py", "return (1 - f) * T[:, j] + f * T[:, j + 1]", "return T[:, j]"),
    ("sensor lag uses the old temperature", "sensors.py", "settled_next = local[n + 1]", "settled_next = local[n]"),
    ("driving plane placed half a cell off", "stack.py", "remaining = cut.thickness - depth", "remaining = cut.thickness - depth - cut.thickness / cut.cells / 2"),
]


def caught(bug) -> tuple[str, bool, str]:
    label, file, old, new = bug
    with tempfile.TemporaryDirectory() as d:
        copy = Path(d) / "copy"
        shutil.copytree(ROOT, copy, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "results", "figures", "*.egg-info"))
        target = copy / "src" / "thermoflux" / file
        text = target.read_text()
        if text.count(old) != 1:
            return label, False, "COULD NOT PLANT THE BUG"
        target.write_text(text.replace(old, new))
        # Only the solver's own tests; the analysis tests are slower and separate.
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "tests/test_verification.py",
                            "tests/test_physics.py"], cwd=copy, capture_output=True, text=True)
        first = next((l for l in r.stdout.splitlines() if l.startswith("FAILED")), "")
        return label, r.returncode == 1, first.split("::")[-1].split(" - ")[0]


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        control, *results = pool.map(caught, BUGS)
    if control[1]:
        sys.exit(f"the unmodified copy already fails: {control[2]}")
    for label, ok, test in results:
        print(f"{'caught' if ok else 'MISSED':7s} {label:42s} {test}")
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)
