"""Batch retargeting of the example clip must reproduce the reference joint angles (first 300 frames).
Bit-identical on the authors' machine; other BLAS/CPU combinations may differ at ~1e-9 deg."""
import argparse, os, sys
from pathlib import Path
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
REF = np.load(REPO / "tests/reference/cmu_124_09_first300.npz")
ROBOTS = sorted({k.split("/")[0] for k in REF.files})


@pytest.mark.parametrize("robot", ROBOTS)
def test_reference(robot, monkeypatch):
    monkeypatch.chdir(REPO)
    from scripts._common import add_common_args, setup, load_clip_from_args
    from h2r.retarget.retargeter import Retargeter
    args = add_common_args(argparse.ArgumentParser()).parse_args(
        ["--config", robot, "--source", "bvh", "--input", "examples/cmu_124_09.bvh"])
    _, _, human_c, robot_c = setup(args)
    clip = load_clip_from_args(args, human_c)
    res = Retargeter(robot_c, clip.rest_points, clip.joint_index, scale_type=args.scale, fps=clip.fps).run_clip(clip)
    for k in ("thetas", "thetas_raw"):
        np.testing.assert_allclose(getattr(res, k)[:300], REF[f"{robot}/{k}"], rtol=0, atol=1e-6)


def test_reference_covers_20_robots():
    assert len(ROBOTS) == 20
