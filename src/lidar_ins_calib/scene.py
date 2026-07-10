"""Parametric calibration scene generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


LEGACY_SCENE_GEOMETRY_SCENES = (
    "single_plane",
    "two_orthogonal_planes",
    "three_orthogonal_planes",
    "multi_plane_spheres",
)

PLANE_GEOMETRY_SCENES = (
    "plane_1_front",
    "plane_2_orthogonal",
    "plane_3_orthogonal",
    "plane_4_room",
    "plane_5_room",
    "plane_6_room",
    "plane_8_diverse",
)

SPHERE_GEOMETRY_SCENES = (
    "sphere_1",
    "sphere_2",
    "sphere_3",
    "sphere_4",
    "sphere_6",
    "sphere_8",
)

GEOMETRY_FAMILY_SCENES = (
    "plane_3_orthogonal",
    "plane_6_room",
    "plane_8_diverse",
    "sphere_4",
    "sphere_8",
    "multi_plane_spheres",
    "plane_6_sphere_8",
)

ALL_SCENE_NAMES = tuple(
    dict.fromkeys(
        LEGACY_SCENE_GEOMETRY_SCENES
        + PLANE_GEOMETRY_SCENES
        + SPHERE_GEOMETRY_SCENES
        + GEOMETRY_FAMILY_SCENES
    )
)


@dataclass(frozen=True)
class PlaneTarget:
    name: str
    normal: np.ndarray
    point: np.ndarray
    u_axis: np.ndarray
    v_axis: np.ndarray
    u_limits: tuple[float, float]
    v_limits: tuple[float, float]


@dataclass(frozen=True)
class SphereTarget:
    name: str
    center: np.ndarray
    radius: float


@dataclass(frozen=True)
class CalibrationScene:
    name: str
    planes: tuple[PlaneTarget, ...]
    spheres: tuple[SphereTarget, ...]

    @property
    def plane_count(self) -> int:
        return len(self.planes)

    @property
    def sphere_count(self) -> int:
        return len(self.spheres)

    @property
    def target_count(self) -> int:
        return self.plane_count + self.sphere_count

    @property
    def unique_plane_normal_count(self) -> int:
        return unique_plane_normal_count(self.planes)


@dataclass(frozen=True)
class SceneSamples:
    points_world: np.ndarray
    target_type: np.ndarray
    target_index: np.ndarray
    points_per_target: tuple[int, ...]


def _unit(values: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    norm = np.linalg.norm(arr)
    if norm == 0.0:
        raise ValueError("Zero vector cannot be normalized.")
    return arr / norm


def _canonical_normal(normal: np.ndarray, tolerance: float = 1.0e-8) -> tuple[float, float, float]:
    vec = _unit(normal)
    pivot = int(np.argmax(np.abs(vec)))
    if vec[pivot] < 0.0:
        vec = -vec
    vec[np.abs(vec) < tolerance] = 0.0
    return tuple(np.round(vec, 8))


def unique_plane_normal_count(planes: tuple[PlaneTarget, ...]) -> int:
    """Count independent plane normal directions, treating n and -n as equal."""

    return len({_canonical_normal(plane.normal) for plane in planes})


def scene_metadata(scene: CalibrationScene) -> dict[str, int]:
    """Return geometry counts written to CSV and reports."""

    return {
        "plane_count": scene.plane_count,
        "unique_plane_normal_count": scene.unique_plane_normal_count,
        "sphere_count": scene.sphere_count,
        "target_count": scene.target_count,
    }


def _orthonormal_axes(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = _unit(normal)
    candidates = np.eye(3)
    ref = candidates[int(np.argmin(np.abs(candidates @ n)))]
    u_axis = _unit(np.cross(ref, n))
    v_axis = _unit(np.cross(n, u_axis))
    return u_axis, v_axis


def _plane(
    name: str,
    normal: list[float] | np.ndarray,
    point: list[float] | np.ndarray,
    u_axis: list[float] | np.ndarray,
    v_axis: list[float] | np.ndarray,
    u_limits: tuple[float, float],
    v_limits: tuple[float, float],
) -> PlaneTarget:
    n = _unit(normal)
    u = _unit(u_axis)
    v = _unit(v_axis)
    if abs(float(np.dot(n, u))) > 1.0e-10 or abs(float(np.dot(n, v))) > 1.0e-10:
        raise ValueError(f"Plane axes for {name} must be perpendicular to the normal.")
    if abs(float(np.dot(u, v))) > 1.0e-10:
        raise ValueError(f"Plane axes for {name} must be mutually orthogonal.")
    return PlaneTarget(
        name=name,
        normal=n,
        point=np.asarray(point, dtype=float),
        u_axis=u,
        v_axis=v,
        u_limits=u_limits,
        v_limits=v_limits,
    )


def _plane_auto_axes(
    name: str,
    normal: list[float] | np.ndarray,
    point: list[float] | np.ndarray,
    u_limits: tuple[float, float],
    v_limits: tuple[float, float],
) -> PlaneTarget:
    u_axis, v_axis = _orthonormal_axes(np.asarray(normal, dtype=float))
    return _plane(name, normal, point, u_axis, v_axis, u_limits, v_limits)


def _room_planes(length: float, width: float, height: float) -> dict[str, PlaneTarget]:
    front = _plane(
        "front_wall",
        [-1, 0, 0],
        [length * 0.55, 0, height * 0.5],
        [0, 1, 0],
        [0, 0, 1],
        (-width * 0.42, width * 0.42),
        (0.2, height * 0.95),
    )
    left = _plane(
        "left_wall",
        [0, 1, 0],
        [length * 0.25, -width * 0.5, height * 0.5],
        [1, 0, 0],
        [0, 0, 1],
        (0.5, length * 0.95),
        (0.2, height * 0.95),
    )
    right = _plane(
        "right_wall",
        [0, -1, 0],
        [length * 0.25, width * 0.5, height * 0.5],
        [1, 0, 0],
        [0, 0, 1],
        (0.5, length * 0.95),
        (0.2, height * 0.95),
    )
    ground = _plane(
        "ground",
        [0, 0, 1],
        [length * 0.4, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        (0.5, length * 0.95),
        (-width * 0.45, width * 0.45),
    )
    ceiling = _plane(
        "ceiling",
        [0, 0, -1],
        [length * 0.4, 0, height],
        [1, 0, 0],
        [0, 1, 0],
        (0.5, length * 0.95),
        (-width * 0.45, width * 0.45),
    )
    back = _plane(
        "back_wall",
        [1, 0, 0],
        [length * 0.92, 0, height * 0.5],
        [0, 1, 0],
        [0, 0, 1],
        (-width * 0.42, width * 0.42),
        (0.2, height * 0.95),
    )
    tilted_a = _plane_auto_axes(
        "tilted_panel_a",
        [-0.55, 0.70, 0.45],
        [length * 0.62, -width * 0.18, height * 0.52],
        (-width * 0.24, width * 0.24),
        (-height * 0.35, height * 0.35),
    )
    tilted_b = _plane_auto_axes(
        "tilted_panel_b",
        [-0.35, -0.58, 0.73],
        [length * 0.78, width * 0.18, height * 0.56],
        (-width * 0.22, width * 0.22),
        (-height * 0.32, height * 0.32),
    )
    return {
        "front": front,
        "left": left,
        "ground": ground,
        "right": right,
        "ceiling": ceiling,
        "back": back,
        "tilted_a": tilted_a,
        "tilted_b": tilted_b,
    }


def _sphere_centers(length: float, width: float, height: float) -> np.ndarray:
    normalized = np.asarray(
        [
            [0.25, -0.30, 0.25],
            [0.45, 0.28, 0.48],
            [0.62, -0.12, 0.72],
            [0.78, 0.25, 0.28],
            [0.35, 0.08, 0.80],
            [0.55, -0.32, 0.18],
            [0.70, 0.05, 0.58],
            [0.88, -0.22, 0.78],
        ],
        dtype=float,
    )
    return np.column_stack(
        [
            normalized[:, 0] * length,
            normalized[:, 1] * width,
            normalized[:, 2] * height,
        ]
    )


def _validate_spheres(centers: np.ndarray, radius: float, length: float, width: float, height: float) -> None:
    lower = np.array([radius, -0.5 * width + radius, radius])
    upper = np.array([length - radius, 0.5 * width - radius, height - radius])
    if np.any(centers < lower) or np.any(centers > upper):
        raise ValueError("Sphere target is outside configured scene boundaries.")
    if len(centers) > 1:
        distances = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=2)
        distances += np.eye(len(centers)) * 1.0e9
        if np.min(distances) <= 2.0 * radius:
            raise ValueError("Sphere targets overlap.")


def _spheres(
    count: int,
    radius: float,
    length: float,
    width: float,
    height: float,
) -> tuple[SphereTarget, ...]:
    centers = _sphere_centers(length, width, height)[:count]
    _validate_spheres(centers, radius, length, width, height)
    return tuple(
        SphereTarget(name=f"sphere_{index + 1}", center=center.copy(), radius=radius)
        for index, center in enumerate(centers)
    )


def create_scene(name: str, config: dict) -> CalibrationScene:
    """Create one of the configured calibration scenes."""

    sim = config["simulation"]
    length = float(sim["scene_length_m"])
    width = float(sim["scene_width_m"])
    height = float(sim["scene_height_m"])
    radius = float(sim.get("sphere_radius_m", 0.18))
    planes = _room_planes(length, width, height)

    plane_sets = {
        "single_plane": ("front",),
        "two_orthogonal_planes": ("front", "left"),
        "three_orthogonal_planes": ("ground", "front", "left"),
        "plane_1_front": ("front",),
        "plane_2_orthogonal": ("front", "left"),
        "plane_3_orthogonal": ("front", "left", "ground"),
        "plane_4_room": ("front", "left", "ground", "right"),
        "plane_5_room": ("front", "left", "ground", "right", "ceiling"),
        "plane_6_room": ("front", "left", "ground", "right", "ceiling", "back"),
        "plane_8_diverse": (
            "front",
            "left",
            "ground",
            "right",
            "ceiling",
            "back",
            "tilted_a",
            "tilted_b",
        ),
    }
    if name in plane_sets:
        return CalibrationScene(name, tuple(planes[key] for key in plane_sets[name]), ())

    if name.startswith("sphere_"):
        try:
            count = int(name.split("_", 1)[1])
        except ValueError as exc:
            raise ValueError(f"Unknown scene: {name}") from exc
        if name not in SPHERE_GEOMETRY_SCENES:
            raise ValueError(f"Unknown scene: {name}")
        return CalibrationScene(name, (), _spheres(count, radius, length, width, height))

    if name == "multi_plane_spheres":
        sphere_count = max(5, int(sim.get("sphere_count", 5)))
        return CalibrationScene(
            name,
            (planes["ground"], planes["left"], planes["right"], planes["front"]),
            _spheres(min(sphere_count, 8), radius, length, width, height),
        )

    if name == "plane_6_sphere_8":
        return CalibrationScene(
            name,
            (
                planes["front"],
                planes["left"],
                planes["ground"],
                planes["right"],
                planes["ceiling"],
                planes["back"],
            ),
            _spheres(8, radius, length, width, height),
        )

    raise ValueError(f"Unknown scene: {name}")


def equal_total_point_counts(scene: CalibrationScene, total_points: int, min_points_per_target: int) -> tuple[int, ...]:
    """Distribute a fixed per-frame point budget across all targets deterministically."""

    if scene.target_count <= 0:
        raise ValueError("Scene produced no calibration targets.")
    if total_points < scene.target_count * min_points_per_target:
        raise ValueError(
            f"total_points_per_frame={total_points} is too small for "
            f"{scene.target_count} targets and min_points_per_target={min_points_per_target}."
        )
    base = total_points // scene.target_count
    remainder = total_points % scene.target_count
    return tuple(base + (1 if index < remainder else 0) for index in range(scene.target_count))


def sample_scene_points(
    scene: CalibrationScene,
    points_per_plane: int,
    points_per_sphere: int,
    rng: np.random.Generator,
    points_per_target: tuple[int, ...] | None = None,
) -> SceneSamples:
    """Sample associated target points in world coordinates."""

    if points_per_target is None:
        points_per_target = tuple(
            [int(points_per_plane)] * len(scene.planes)
            + [int(points_per_sphere)] * len(scene.spheres)
        )
    if len(points_per_target) != scene.target_count:
        raise ValueError("points_per_target length must match scene target count.")

    points: list[np.ndarray] = []
    target_type: list[int] = []
    target_index: list[int] = []
    counts = list(points_per_target)

    for plane_index, plane in enumerate(scene.planes):
        count = int(counts[plane_index])
        u = rng.uniform(plane.u_limits[0], plane.u_limits[1], size=count)
        v = rng.uniform(plane.v_limits[0], plane.v_limits[1], size=count)
        plane_points = plane.point + u[:, None] * plane.u_axis + v[:, None] * plane.v_axis
        points.append(plane_points)
        target_type.extend([0] * count)
        target_index.extend([plane_index] * count)

    sphere_offset = len(scene.planes)
    for sphere_index, sphere in enumerate(scene.spheres):
        count = int(counts[sphere_offset + sphere_index])
        dirs = rng.normal(size=(count, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        sphere_points = sphere.center + sphere.radius * dirs
        points.append(sphere_points)
        target_type.extend([1] * count)
        target_index.extend([sphere_index] * count)

    if not points:
        raise ValueError("Scene produced no calibration target points.")
    return SceneSamples(
        points_world=np.vstack(points),
        target_type=np.asarray(target_type, dtype=np.int8),
        target_index=np.asarray(target_index, dtype=np.int32),
        points_per_target=points_per_target,
    )
