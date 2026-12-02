"""Human data contract — adapter output = Retargeter input. Scale 1.0 (meters), Pelvis origin."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

EE_KEYS = ('spine', 'head', 'l_hand', 'r_hand', 'l_forearm', 'r_forearm')


@dataclass
class HumanFrame:
    points: np.ndarray                  # (J,3)
    ee_ori: dict                        # EE_KEYS → (3,3)
    dt: Optional[float] = None          # seconds. None → fixed period

    def validate(self, n_joints: Optional[int] = None) -> None:
        p = np.asarray(self.points)
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError(f"points must be (J,3), got {p.shape}")
        if n_joints is not None and p.shape[0] != n_joints:
            raise ValueError(f"points has {p.shape[0]} joints, expected {n_joints}")
        for k in EE_KEYS:
            if k not in self.ee_ori:
                raise ValueError(f"ee_ori missing key '{k}' (required: {EE_KEYS})")
            if np.asarray(self.ee_ori[k]).shape != (3, 3):
                raise ValueError(f"ee_ori['{k}'] must be (3,3), got {np.asarray(self.ee_ori[k]).shape}")


@dataclass
class HumanClip:
    points: np.ndarray                  # (F,J,3) rest not included
    ee_ori: dict                        # EE_KEYS → (F,3,3)
    rest_points: np.ndarray             # (J,3)
    joint_index: dict                   # semantic name → index | None
    fps: float
    source: str

    def __len__(self) -> int:
        return int(self.points.shape[0])

    def frame(self, i: int) -> HumanFrame:
        return HumanFrame(points=np.array(self.points[i], dtype=float, copy=True),
                          ee_ori={k: np.array(self.ee_ori[k][i], dtype=float, copy=True) for k in EE_KEYS})

    def validate(self) -> None:
        F = len(self)
        if self.points.ndim != 3 or self.points.shape[2] != 3:
            raise ValueError(f"points must be (F,J,3), got {self.points.shape}")
        if np.asarray(self.rest_points).shape != self.points.shape[1:]:
            raise ValueError("rest_points shape must match points[0]")
        for k in EE_KEYS:
            if k not in self.ee_ori or self.ee_ori[k].shape != (F, 3, 3):
                raise ValueError(f"ee_ori['{k}'] must be (F,3,3)")
