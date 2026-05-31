import math
import json
from pathlib import Path

import numpy as np


DEFAULT_WAREHOUSE_SHELVES = [
    {"name": "S1", "x1": 6.0, "y1": 2.0, "x2": 7.2, "y2": 8.4},
    {"name": "S2", "x1": 9.3, "y1": 2.0, "x2": 10.7, "y2": 7.5},
    {"name": "S3", "x1": 12.8, "y1": 2.0, "x2": 14.0, "y2": 8.4},
    {"name": "S4", "x1": 6.0, "y1": 11.6, "x2": 7.2, "y2": 18.0},
    {"name": "S5", "x1": 9.3, "y1": 12.5, "x2": 10.7, "y2": 18.0},
    {"name": "S6", "x1": 12.8, "y1": 11.6, "x2": 14.0, "y2": 18.0},
    {"name": "PACK", "x1": 9.0, "y1": 9.0, "x2": 11.0, "y2": 11.0},
]

WAREHOUSE_SHELVES = [dict(rect) for rect in DEFAULT_WAREHOUSE_SHELVES]
WAREHOUSE_MAP_META = {
    "name": "default_multi_shelf",
    "map_size": 20.0,
    "source": "built_in",
}


def normalize_obstacles(obstacles):
    normalized = []
    for index, rect in enumerate(obstacles or [], start=1):
        normalized.append({
            "name": str(rect.get("name") or f"O{index}"),
            "x1": float(rect["x1"]),
            "y1": float(rect["y1"]),
            "x2": float(rect["x2"]),
            "y2": float(rect["y2"]),
        })
    return normalized


def set_warehouse_layout(obstacles, name="custom", map_size=20.0, source="runtime"):
    normalized = normalize_obstacles(obstacles)
    if not normalized:
        raise ValueError("warehouse map must contain at least one obstacle rectangle")
    WAREHOUSE_SHELVES[:] = normalized
    WAREHOUSE_MAP_META.clear()
    WAREHOUSE_MAP_META.update({
        "name": name,
        "map_size": float(map_size),
        "source": source,
    })
    return WAREHOUSE_SHELVES


def load_warehouse_map(path):
    map_path = Path(path)
    data = json.loads(map_path.read_text(encoding="utf-8"))
    obstacles = data.get("obstacles", data if isinstance(data, list) else [])
    set_warehouse_layout(
        obstacles,
        name=data.get("name", map_path.stem) if isinstance(data, dict) else map_path.stem,
        map_size=data.get("map_size", 20.0) if isinstance(data, dict) else 20.0,
        source=str(map_path),
    )
    return data


def current_map_meta():
    return dict(WAREHOUSE_MAP_META)


def obstacle_summary(obstacles=None):
    obstacles = WAREHOUSE_SHELVES if obstacles is None else obstacles
    return "; ".join(
        f"{s['name']}=[({s['x1']},{s['y1']}),({s['x2']},{s['y2']})]"
        for s in obstacles
    )


def rect_center(rect):
    return np.array([(rect["x1"] + rect["x2"]) / 2.0, (rect["y1"] + rect["y2"]) / 2.0], dtype=float)


def point_rect_clearance(pos, rect):
    x, y = float(pos[0]), float(pos[1])
    inside_x = rect["x1"] <= x <= rect["x2"]
    inside_y = rect["y1"] <= y <= rect["y2"]
    if inside_x and inside_y:
        return -min(x - rect["x1"], rect["x2"] - x, y - rect["y1"], rect["y2"] - y)
    dx = max(rect["x1"] - x, 0.0, x - rect["x2"])
    dy = max(rect["y1"] - y, 0.0, y - rect["y2"])
    return math.hypot(dx, dy)


def clearance(pos, obstacles=WAREHOUSE_SHELVES):
    return min(point_rect_clearance(pos, rect) for rect in obstacles)


def point_in_obstacle(pos, obstacles=WAREHOUSE_SHELVES):
    return clearance(pos, obstacles) < 0.0


def segment_clearance(start, end, obstacles=WAREHOUSE_SHELVES, samples=48):
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    best = float("inf")
    for t in np.linspace(0.0, 1.0, samples):
        best = min(best, clearance(start + (end - start) * t, obstacles))
    return float(best)


def nearest_obstacle(pos, obstacles=WAREHOUSE_SHELVES):
    return min(obstacles, key=lambda rect: point_rect_clearance(pos, rect))


def obstacle_repulsion(pos, obstacles=WAREHOUSE_SHELVES, margin=2.0):
    pos = np.asarray(pos, dtype=float)
    force = np.zeros(2, dtype=float)
    for rect in obstacles:
        closest = np.array([
            np.clip(pos[0], rect["x1"], rect["x2"]),
            np.clip(pos[1], rect["y1"], rect["y2"]),
        ], dtype=float)
        vec = pos - closest
        dist = np.linalg.norm(vec)
        if dist < 1e-6:
            vec = pos - rect_center(rect)
            dist = np.linalg.norm(vec)
        if dist < 1e-6:
            vec = np.array([1.0, 0.0], dtype=float)
            dist = 1.0
        clear = point_rect_clearance(pos, rect)
        if clear < margin:
            force += vec / dist * ((margin - clear) / max(margin, 1e-6))
    return force
