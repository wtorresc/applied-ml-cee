"""The command line, seeding, data paths, and output writers shared by the figure scripts.

Figure scripts record computed results in ``numbers.json`` with ``write_numbers``.
The GPU experiments use ``write_run_numbers`` to include timing for Lecture 28.
The ``write_tex_macros`` helper supplies ``numbers.tex`` for TikZ diagrams.
Datasets and simulators used by more than one lecture have their own
modules: ``concrete.py``, ``bridges.py``, ``buildings.py``, ``ltown.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import warnings
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, SupportsFloat

import numpy as np

if TYPE_CHECKING:
    import torch

DATA_DIR: Path = Path(__file__).resolve().parents[2] / "data"
MINUS: str = "\N{MINUS SIGN}"  # typeset minus for slides and diagrams; "-" is a hyphen


# ---------------------------------------------------------------------------------------------
# Command line, seeding, and inputs


def parse_out_dir(description: str) -> Path:
    """Parse the ``--out`` directory argument shared by all figure scripts and create it.

    Args:
        description: Help text for the script.

    Returns:
        The output directory (it exists on return).
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output directory for the PNG figures, numbers.json, numbers.tex",
    )
    out: Path = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    return out


def seed_all(seed: int) -> None:
    """Seed Python's, NumPy's, and, if the script imported it, PyTorch's global generators.

    Scripts also seed their own ``np.random.default_rng`` and scikit-learn ``random_state``; the
    global seeds cover any library that draws from the global generators. String hashing is
    fixed only when ``PYTHONHASHSEED`` is set before Python starts, as the Makefile does; a
    script run by hand without it gets a warning.

    Args:
        seed: The seed for every generator.
    """
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 (the legacy global generator other libraries draw from)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)  # seeds the CPU and every CUDA device
    if os.environ.get("PYTHONHASHSEED") != "0":
        warnings.warn(
            "PYTHONHASHSEED is not 0: run the script through the Makefile, or set it before "
            "Python starts, for reproducible string hashing",
            stacklevel=2,
        )


def prepare_model(model: torch.nn.Module, device: torch.device) -> None:
    """Move model parameters to the experiment device and disable training-time dropout."""
    model.to(device)
    model.eval()


def require(path: Path, fetch_script: str, *then: str) -> Path:
    """Return ``path`` if it exists; otherwise say which script downloads it.

    Args:
        path: A file under ``data/``.
        fetch_script: First script to run from the repository root.
        then: Further derivation scripts in the order they must run.

    Returns:
        ``path``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
    """
    if path.exists():
        return path
    commands = []
    for script in (fetch_script, *then):
        name = Path(script).name
        interpreter = "python" if name.endswith(".py") else "bash"
        command = f"{interpreter} scripts/{name}"
        if name == "fetch_osha_sir.sh":
            command += " /path/to/downloaded.zip"
        commands.append(f"`{command}`")
    raise FileNotFoundError(f"{path} not found. Run {', then '.join(commands)}")


def conformal_rank(n: int, alpha: float | Decimal) -> int:
    """Return the one-based split-conformal rank, including out-of-range endpoints.

    Compute the ceiling in decimal arithmetic so an exact integer rank cannot
    move up by one due to the binary representation of the miscoverage level.
    """
    return math.ceil((n + 1) * (1 - Decimal(str(alpha))))


def finite_float64(values: np.ndarray, name: str) -> np.ndarray:
    """Convert a nonempty real array to double precision without rounding its values.

    Args:
        values: Numeric inputs to a calculation in double precision.
        name: Input name for error messages.

    Returns:
        A finite float64 array of the original shape.

    Raises:
        TypeError: If the array contains nonnumeric, complex or boolean values.
        ValueError: If empty, nonfinite or not exactly representable in float64.
    """
    array = np.asarray(values)
    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numbers")
    if not array.size or not np.isfinite(array).all():
        raise ValueError(f"{name} must be nonempty and finite")
    return array.astype(np.float64, casting="same_value", copy=False)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    """Root-mean-square difference of two arrays of the same shape.

    Args:
        a: Predictions (or any array).
        b: Targets, the same shape as ``a``.

    Returns:
        sqrt(mean((a - b)^2)).

    Raises:
        TypeError: If the inputs are not real numeric arrays.
        ValueError: If shapes differ, inputs are empty or non-finite, or integer
            values would lose precision when converted for subtraction.
        FloatingPointError: If arithmetic overflows.
    """
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape:
        raise ValueError(f"RMSE shapes differ: {x.shape} and {y.shape}")
    if x.dtype.kind not in "iuf" or y.dtype.kind not in "iuf":
        raise TypeError("RMSE requires real numbers")
    if not x.size or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("RMSE requires nonempty, finite inputs")
    # Promote before subtraction. Unsigned differences and integer squares
    # can wrap without a warning. Preserve the precision of trained models.
    dtype = np.result_type(x, y, np.float32)
    if x.dtype.kind in "iu" or y.dtype.kind in "iu":
        dtype = np.result_type(dtype, np.float64)
    with np.errstate(over="raise", invalid="raise"):
        left = x.astype(dtype, casting="same_value", copy=False)
        right = y.astype(dtype, casting="same_value", copy=False)
        error = left - right
        return float(np.sqrt(np.mean(np.square(error))))


# ---------------------------------------------------------------------------------------------
# Rounding and outputs


def rnd(v: SupportsFloat, nd: int) -> float:
    """Round a number for ``numbers.json`` once, where it is produced.

    Args:
        v: The value (a Python or NumPy number).
        nd: Decimal places.

    Returns:
        A Python float; ``-0.0`` becomes ``0.0`` so no slide shows a signed zero.
    """
    return round(float(v), nd) + 0.0


def pct(v: SupportsFloat, nd: int = 1) -> float:
    """A share as a percentage, rounded.

    Args:
        v: A share in [0, 1].
        nd: Decimal places of the percentage.

    Returns:
        100 v, rounded to ``nd`` places.
    """
    return rnd(100 * float(v), nd)


def jsonable(obj: object) -> object:
    """Convert a nested result to plain Python for ``json``.

    Keys starting with ``_`` are private (kept for later computations, not quoted) and are
    dropped; NumPy scalars become Python numbers; tuples become lists; ``-0.0`` becomes ``0.0``.

    Args:
        obj: Nested dicts, lists, tuples, and scalars.

    Returns:
        The same structure in built-in types.

    Raises:
        ValueError: If two keys have the same string representation.
        TypeError: On a NumPy array. Round and convert it where the number is produced, so the
            precision a slide quotes is visible there.
    """
    if isinstance(obj, dict):
        result = {}
        for key, value in obj.items():
            name = str(key)
            if name.startswith("_"):
                continue
            if name in result:
                raise ValueError(f"duplicate key after JSON conversion: {name!r}")
            result[name] = jsonable(value)
        return result
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        raise TypeError(f"array of shape {obj.shape} in numbers.json; convert it at its source")
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        return obj + 0.0  # -0.0 + 0.0 is 0.0; every other float is unchanged
    return obj


def write_numbers(numbers: Mapping[str, object], out_dir: Path) -> Path:
    """Write ``numbers.json``: every number the lecture's slides quote.

    Args:
        numbers: The lecture's results (see ``jsonable`` for what is allowed).
        out_dir: The figure directory.

    Returns:
        The path written.

    Raises:
        ValueError: If a number is NaN or infinite (JSON has no such values).
    """
    path = out_dir / "numbers.json"
    text = json.dumps(jsonable(dict(numbers)), indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def write_run_numbers(numbers: Mapping[str, object], out_dir: Path, started: float) -> Path:
    """Record the duration and end time for the Lecture 28 energy estimate.

    Args:
        numbers: Results of one figure script.
        out_dir: Where to write the results.
        started: Reading of time.perf_counter() at the start of the run.

    Returns:
        The path to numbers.json. The monotonic clock measures elapsed
        time. Unix time locates overlapping runs even after a checkout.
    """
    record = dict(numbers)
    record["minutes"] = (time.perf_counter() - started) / 60
    record["run_end_unix_seconds"] = time.time()
    return write_numbers(record, out_dir)


def tex_num(x: float, spec: str = "") -> str:
    """Format a number for a slide or a diagram, with a typeset minus sign.

    Args:
        x: The value, already at full precision (round only here, once).
        spec: A format spec, e.g. ``".2f"``, ``"+.1f"``, ``",.0f"``.

    Returns:
        The formatted number; a negative one starts with U+2212.
    """
    return format(x, spec).replace("-", MINUS)


def write_tex_macros(macros: Mapping[str, str], out_dir: Path, source: str) -> Path:
    r"""Write ``numbers.tex``: one ``\newcommand`` per macro, for the lecture's diagrams.

    Values are written as given: format numbers with ``tex_num``. Hyphens in text values
    stay hyphens (a road named I-55, a range 1950-1979).

    Args:
        macros: Macro name (without the backslash) to its LaTeX text.
        out_dir: The figure directory.
        source: The figure script's file name, for the header comment.

    Returns:
        The path written.
    """
    lines = [f"% Generated by figures/{source}. Do not edit."]
    lines += [f"\\newcommand{{\\{name}}}{{{value}}}" for name, value in macros.items()]
    path = out_dir / "numbers.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
