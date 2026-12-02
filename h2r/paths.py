"""Input-data roots. Priority: explicit argument > environment variable > none (use --input)."""
from __future__ import annotations

import os
from pathlib import Path


def _root(override, env):
    v = override or os.environ.get(env)
    if not v:
        raise FileNotFoundError(f"no data root: pass --input FILE, or set --data-root/--lafan-root or ${env}")
    return Path(v)


def data_root(override=None) -> Path:
    return _root(override, "G_HERO_DATA_ROOT")


def lafan_root(override=None) -> Path:
    return _root(override, "G_HERO_LAFAN_ROOT")


def smpl_pkl_path(title, root=None) -> Path:
    return data_root(root) / "output" / "demo" / str(title) / "wham_output.pkl"


def bvh_path(title, root=None) -> Path:
    return data_root(root) / "MoCap" / f"{title}.bvh"


def lafan_bvh_path(title, root=None) -> Path:
    return lafan_root(root) / f"{title}.bvh"
