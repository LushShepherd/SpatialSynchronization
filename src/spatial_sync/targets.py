"""Calibration target primitives and analytic ray tracing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


Array = np.ndarray
EPS = 1.0e-10


def _unit(values: Iterable[float] | Array) -> Array:
    arr = np.asarray(values, dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        raise ValueError("Cannot normalize a zero vector.")
    return arr / norm


def _auto_axes(normal: Array) -> tuple[Array, Array]:
    n = _unit(normal)
    basis = np.eye(3)
    ref = basis[int(np.argmin(np.abs(basis @ n)))]
    u_axis = _unit(np.cross(ref, n))
    v_axis = _unit(np.cross(n, u_axis))
    return u_axis, v_axis


@dataclass(frozen=True)
class Intersection:
    """One valid positive ray-target intersection."""

    distance_m: float
    point_w: Array
    target_type: str
    target_id: str
    target_index: int
    local_uv: tuple[float, float] | None = None


@dataclass(frozen=True)
class TraceResult:
    """Nearest hit plus farther occluded intersections for one ray."""

    hit: Intersection | None
    occluded: tuple[Intersection, ...]


@dataclass(frozen=True)
class FinitePlane:
    """Finite rectangular plane target."""

    target_id: str
    center_w: Array
    normal_w: Array
    u_axis_w: Array
    v_axis_w: Array
    width_m: float
    height_m: float

    @classmethod
    def from_mapping(cls, data: dict) -> "FinitePlane":
        normal = _unit(data["normal"])
        if "u_axis" in data and "v_axis" in data:
            u_axis = _unit(data["u_axis"])
            v_axis = _unit(data["v_axis"])
        elif "u_axis" in data:
            u_axis = _unit(data["u_axis"])
            u_axis = _unit(u_axis - np.dot(u_axis, normal) * normal)
            v_axis = _unit(np.cross(normal, u_axis))
        elif "v_axis" in data:
            v_axis = _unit(data["v_axis"])
            v_axis = _unit(v_axis - np.dot(v_axis, normal) * normal)
            u_axis = _unit(np.cross(v_axis, normal))
        else:
            u_axis, v_axis = _auto_axes(normal)
        plane = cls(
            target_id=str(data["id"]),
            center_w=np.asarray(data["center_m"], dtype=float),
            normal_w=normal,
            u_axis_w=u_axis,
            v_axis_w=v_axis,
            width_m=float(data["width_m"]),
            height_m=float(data["height_m"]),
        )
        plane.validate()
        return plane

    def validate(self) -> None:
        for name, vector in {
            "normal": self.normal_w,
            "u_axis": self.u_axis_w,
            "v_axis": self.v_axis_w,
        }.items():
            if not np.isclose(np.linalg.norm(vector), 1.0, atol=1.0e-10):
                raise ValueError(f"Plane {self.target_id} {name} is not unit length.")
        if abs(float(np.dot(self.normal_w, self.u_axis_w))) > 1.0e-10:
            raise ValueError(f"Plane {self.target_id} u_axis is not perpendicular to normal.")
        if abs(float(np.dot(self.normal_w, self.v_axis_w))) > 1.0e-10:
            raise ValueError(f"Plane {self.target_id} v_axis is not perpendicular to normal.")
        if abs(float(np.dot(self.u_axis_w, self.v_axis_w))) > 1.0e-10:
            raise ValueError(f"Plane {self.target_id} axes are not orthogonal.")
        if self.width_m <= 0.0 or self.height_m <= 0.0:
            raise ValueError(f"Plane {self.target_id} dimensions must be positive.")

    def intersect(self, origin_w: Array, direction_w: Array, target_index: int) -> Intersection | None:
        denom = float(np.dot(direction_w, self.normal_w))
        if abs(denom) <= EPS:
            return None
        distance = float(np.dot(self.center_w - origin_w, self.normal_w) / denom)
        if distance <= EPS:
            return None
        point = origin_w + distance * direction_w
        offset = point - self.center_w
        u = float(np.dot(offset, self.u_axis_w))
        v = float(np.dot(offset, self.v_axis_w))
        if abs(u) > 0.5 * self.width_m + 1.0e-10:
            return None
        if abs(v) > 0.5 * self.height_m + 1.0e-10:
            return None
        return Intersection(distance, point, "plane", self.target_id, target_index, (u, v))

    def residual(self, point_w: Array) -> float:
        return float(np.dot(np.asarray(point_w, dtype=float) - self.center_w, self.normal_w))

    def to_json(self) -> dict:
        return {
            "id": self.target_id,
            "type": "plane",
            "center_m": self.center_w.tolist(),
            "normal": self.normal_w.tolist(),
            "u_axis": self.u_axis_w.tolist(),
            "v_axis": self.v_axis_w.tolist(),
            "width_m": self.width_m,
            "height_m": self.height_m,
        }


@dataclass(frozen=True)
class Sphere:
    """Spherical target."""

    target_id: str
    center_w: Array
    radius_m: float

    @classmethod
    def from_mapping(cls, data: dict) -> "Sphere":
        sphere = cls(
            target_id=str(data["id"]),
            center_w=np.asarray(data["center_m"], dtype=float),
            radius_m=float(data["radius_m"]),
        )
        if sphere.radius_m <= 0.0:
            raise ValueError(f"Sphere {sphere.target_id} radius must be positive.")
        return sphere

    def intersect(self, origin_w: Array, direction_w: Array, target_index: int) -> Intersection | None:
        oc = origin_w - self.center_w
        b = 2.0 * float(np.dot(direction_w, oc))
        c = float(np.dot(oc, oc) - self.radius_m**2)
        disc = b * b - 4.0 * c
        if disc < 0.0:
            return None
        root = float(np.sqrt(max(disc, 0.0)))
        candidates = [(-b - root) * 0.5, (-b + root) * 0.5]
        positives = [value for value in candidates if value > EPS]
        if not positives:
            return None
        distance = float(min(positives))
        point = origin_w + distance * direction_w
        return Intersection(distance, point, "sphere", self.target_id, target_index, None)

    def residual(self, point_w: Array) -> float:
        return float(np.linalg.norm(np.asarray(point_w, dtype=float) - self.center_w) - self.radius_m)

    def to_json(self) -> dict:
        return {
            "id": self.target_id,
            "type": "sphere",
            "center_m": self.center_w.tolist(),
            "radius_m": self.radius_m,
        }


@dataclass(frozen=True)
class Scene:
    """Calibration scene containing independent finite planes and spheres."""

    name: str
    planes: tuple[FinitePlane, ...]
    spheres: tuple[Sphere, ...]

    @classmethod
    def from_config(cls, config: dict) -> "Scene":
        targets = config["targets"]
        sphere_radius = targets.get("sphere_radius_m")
        sphere_items = []
        for item in targets.get("spheres", []):
            sphere_data = dict(item)
            if sphere_radius is not None:
                sphere_data["radius_m"] = float(sphere_radius)
            sphere_items.append(sphere_data)
        return cls(
            name=str(targets.get("scene_name", "configured_scene")),
            planes=tuple(FinitePlane.from_mapping(item) for item in targets.get("planes", [])),
            spheres=tuple(Sphere.from_mapping(item) for item in sphere_items),
        )

    @property
    def target_count(self) -> int:
        return len(self.planes) + len(self.spheres)

    @property
    def plane_count(self) -> int:
        return len(self.planes)

    @property
    def sphere_count(self) -> int:
        return len(self.spheres)

    def trace_ray(self, origin_w: Array, direction_w: Array) -> TraceResult:
        hits: list[Intersection] = []
        for index, plane in enumerate(self.planes):
            hit = plane.intersect(origin_w, direction_w, index)
            if hit is not None:
                hits.append(hit)
        offset = len(self.planes)
        for index, sphere in enumerate(self.spheres):
            hit = sphere.intersect(origin_w, direction_w, offset + index)
            if hit is not None:
                hits.append(hit)
        if not hits:
            return TraceResult(None, ())
        ordered = tuple(sorted(hits, key=lambda item: item.distance_m))
        return TraceResult(ordered[0], ordered[1:])

    def to_json(self) -> dict:
        return {
            "scene_name": self.name,
            "planes": [plane.to_json() for plane in self.planes],
            "spheres": [sphere.to_json() for sphere in self.spheres],
        }
