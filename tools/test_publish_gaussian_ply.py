"""Tests of publish_gaussian_ply.py's --rasterize-mode.

    python3 -m pytest tools/test_publish_gaussian_ply.py
"""

import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import publish_gaussian_ply as publisher  # noqa: E402
from gaussian_splatting_msgs.msg import GaussianSplats  # noqa: E402


def write_ply(path, scales, count=5):
    """A PLY as the 3DGS (three scales) or 2DGS (two) reference writes it."""
    names = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(9)] + ["opacity"]
             + [f"scale_{i}" for i in range(scales)] + [f"rot_{i}" for i in range(4)])
    values = np.random.default_rng(1).normal(size=(count, len(names))).astype("<f4")
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {count}"]
    header += [f"property float {name}" for name in names] + ["end_header", ""]
    path.write_bytes("\n".join(header).encode() + values.tobytes())
    return str(path)


def fields(msg):
    return {name: getattr(msg, name) for name in msg.get_fields_and_field_types()}


def test_the_default_is_classic(tmp_path):
    for scales in (2, 3):
        msg, _, _ = publisher.load_splat_ply(write_ply(tmp_path / "a.ply", scales))
        assert msg.rasterize_mode == GaussianSplats.RASTERIZE_MODE_CLASSIC


def test_antialiased_changes_the_mode_and_nothing_else(tmp_path):
    path = write_ply(tmp_path / "a.ply", 3)
    classic = fields(publisher.load_splat_ply(path)[0])
    antialiased = fields(publisher.load_splat_ply(path, rasterize_mode="antialiased")[0])
    assert antialiased.pop("rasterize_mode") == GaussianSplats.RASTERIZE_MODE_ANTIALIASED
    classic.pop("rasterize_mode")
    assert len(classic["means"]) == 15
    assert antialiased == classic


def test_2dgs_has_no_antialiased_mode(tmp_path):
    path = write_ply(tmp_path / "a.ply", 2)
    with pytest.raises(ValueError, match="2DGS file has no antialiased mode"):
        publisher.load_splat_ply(path, rasterize_mode="antialiased")


@pytest.mark.parametrize("mode, message", [
    ("antialiased", "2DGS file has no antialiased mode"), ("smooth", "invalid choice")])
def test_the_command_line_refuses_plainly(tmp_path, mode, message):
    run = subprocess.run(
        [sys.executable, publisher.__file__, write_ply(tmp_path / "a.ply", 2),
         "--rasterize-mode", mode], capture_output=True, text=True, timeout=60)
    assert run.returncode != 0
    assert message in run.stderr
    assert "Traceback" not in run.stderr
