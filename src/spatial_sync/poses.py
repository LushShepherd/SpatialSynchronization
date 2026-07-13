"""Static pose library for LiDAR-INS calibration scans."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


Array = np.ndarray


@dataclass(frozen=True)
class StaticPose:
    """One static INS pose and number of complete LiDAR scans collected there."""

    pose_index: int
    position_wi_m: Array
    rotation_wi: Rotation
    scans: int

    def to_json(self) -> dict:
        return {
            "pose_index": self.pose_index,
            "position_wi_m": self.position_wi_m.tolist(),
            "euler_xyz_deg": self.rotation_wi.as_euler("xyz", degrees=True).tolist(),
            "scans": self.scans,
        }


def load_static_poses(config: dict) -> tuple[StaticPose, ...]:
    pose_items = config["poses"]["items"]
    poses: list[StaticPose] = []
    for index, item in enumerate(pose_items):
        scans = int(item.get("scans", 1))
        if scans < 1:
            raise ValueError("Each static pose must request at least one scan.")
        poses.append(
            StaticPose(
                pose_index=int(item.get("pose_index", index)),
                position_wi_m=np.asarray(item["position_m"], dtype=float),
                rotation_wi=Rotation.from_euler("xyz", item.get("euler_xyz_deg", [0.0, 0.0, 0.0]), degrees=True),
                scans=scans,
            )
        )
    if not poses:
        raise ValueError("At least one static pose is required.")
    _validate_workspace(config, poses)
    return tuple(poses)


def _validate_workspace(config: dict, poses: list[StaticPose]) -> None:
    limit = float(config["poses"].get("workspace_max_dimension_m", 20.0))
    coords = np.vstack([pose.position_wi_m for pose in poses])
    span = np.max(coords, axis=0) - np.min(coords, axis=0)
    if float(np.max(span)) > limit + 1.0e-12:
        raise ValueError("Pose library exceeds configured workspace dimension.")
