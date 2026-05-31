import json
import re
from pathlib import Path

import numpy as np

from utils.warehouse_layout import WAREHOUSE_SHELVES, clearance, nearest_obstacle, segment_clearance


DEFAULT_INSTRUCTION = "先去 A 区(5,5)取货，然后避开障碍物送往 B 区(15,15)"
DEFAULT_ENV_INFO = "地图 20x20，(10,10) 处有一个直径 2m 的圆形障碍物。必须绕行！坐标系原点在左下角。"
DEFAULT_TASKS = [
    {"id": 1, "type": "Navigate", "target": [5.0, 5.0], "desc": "Pick up at A", "depends_on": []},
    {"id": 2, "type": "Navigate", "target": [15.0, 15.0], "desc": "Deliver to B", "depends_on": [1]},
]


def load_task_config(path=None, instruction=None, env_info=None, tasks_json=None):
    config = {
        "instruction": instruction or DEFAULT_INSTRUCTION,
        "env_info": env_info or DEFAULT_ENV_INFO,
        "tasks": [dict(task) for task in DEFAULT_TASKS],
    }
    if path:
        user_config = json.loads(Path(path).read_text(encoding="utf-8"))
        config.update({key: value for key, value in user_config.items() if value is not None})
    if tasks_json:
        config["tasks"] = json.loads(tasks_json)
    if instruction:
        config["instruction"] = instruction
        if not tasks_json and not path:
            parsed = parse_tasks_from_instruction(instruction)
            if parsed:
                config["tasks"] = parsed
    if env_info:
        config["env_info"] = env_info
    normalize_tasks(config)
    return config


def normalize_tasks(config):
    tasks = []
    for index, task in enumerate(config.get("tasks") or DEFAULT_TASKS, start=1):
        normalized = dict(task)
        normalized["id"] = index
        normalized.setdefault("type", "Navigate")
        normalized.setdefault("desc", f"Task {normalized['id']}")
        normalized["depends_on"] = [] if index == 1 else [tasks[-1]["id"]]
        target = normalized.get("target", [15.0, 15.0])
        if isinstance(target, dict):
            target = [target.get("x", target.get("X", 15.0)), target.get("y", target.get("Y", 15.0))]
        safe_target, adjusted = ensure_safe_target(target)
        normalized["target"] = safe_target
        if adjusted:
            normalized["adjusted_target_from"] = [float(target[0]), float(target[1])]
            normalized["desc"] = f"{normalized['desc']}（航点已校正到可通行区域）"
        tasks.append(normalized)
    config["tasks"] = tasks
    return config


def cap_task_dag(tasks, max_nodes=12):
    tasks = [dict(task) for task in tasks or []]
    max_nodes = max(2, int(max_nodes or 12))
    if len(tasks) <= max_nodes:
        return tasks, False

    anchor_tokens = ("A区", "B区", "C区", "D区", "E区", "F区", "A ", "B ", "C ", "D ", "E ", "F ")
    key_targets = (
        (3.0, 3.0),
        (16.0, 4.0),
        (16.0, 16.0),
        (4.0, 17.0),
        (18.0, 8.0),
        (2.0, 18.0),
    )

    selected = {0, len(tasks) - 1}
    for index, task in enumerate(tasks):
        desc = str(task.get("desc", ""))
        target = task.get("target", [])
        is_anchor = any(token in desc for token in anchor_tokens)
        try:
            point = (round(float(target[0]), 1), round(float(target[1]), 1))
        except Exception:
            point = None
        if is_anchor or point in key_targets:
            selected.add(index)

    remaining_slots = max_nodes - len(selected)
    if remaining_slots > 0:
        candidates = [index for index in range(len(tasks)) if index not in selected]
        if candidates:
            if len(candidates) <= remaining_slots:
                selected.update(candidates)
            else:
                positions = np.linspace(0, len(candidates) - 1, remaining_slots)
                selected.update(candidates[int(round(pos))] for pos in positions)
    if len(selected) > max_nodes:
        ordered = sorted(selected)
        positions = np.linspace(0, len(ordered) - 1, max_nodes)
        selected = {ordered[int(round(pos))] for pos in positions}
        selected.update({0, len(tasks) - 1})
        while len(selected) > max_nodes:
            removable = [index for index in sorted(selected) if index not in (0, len(tasks) - 1)]
            selected.remove(removable[len(removable) // 2])

    capped = []
    for new_id, old_index in enumerate(sorted(selected)[:max_nodes], start=1):
        item = dict(tasks[old_index])
        item["id"] = new_id
        item["depends_on"] = [] if new_id == 1 else [new_id - 1]
        if len(tasks) > max_nodes:
            item["dag_cap_note"] = f"kept from original LLM node {old_index + 1}/{len(tasks)}"
        capped.append(item)
    return capped, True


def expand_task_dag(tasks, min_nodes=8, max_nodes=12, min_clearance=0.85):
    expanded = [dict(task) for task in tasks or []]
    if len(expanded) < 2:
        return expanded, False

    max_nodes = max(2, int(max_nodes or 12))
    min_nodes = max(2, min(int(min_nodes or 8), max_nodes))
    changed = False

    while len(expanded) < max_nodes:
        segment_index = _segment_to_expand(expanded, min_nodes, min_clearance)
        if segment_index is None:
            break

        start = np.asarray(expanded[segment_index - 1]["target"], dtype=float)
        end = np.asarray(expanded[segment_index]["target"], dtype=float)
        waypoint = _best_route_waypoint(start, end, min_clearance)
        if waypoint is None:
            break

        prev_desc = expanded[segment_index - 1].get("desc", f"Task {segment_index}")
        next_desc = expanded[segment_index].get("desc", f"Task {segment_index + 1}")
        expanded.insert(segment_index, {
            "id": segment_index + 1,
            "type": "Navigate",
            "target": waypoint,
            "desc": f"绕行仓储通道安全航点（{prev_desc} -> {next_desc}）",
            "depends_on": [segment_index],
            "dag_expand_note": "inserted to keep warehouse path clear",
        })
        _renumber_linear_tasks(expanded)
        changed = True

        if len(expanded) >= min_nodes and _all_segments_clear(expanded, min_clearance):
            break

    return expanded, changed


def _segment_to_expand(tasks, min_nodes, min_clearance):
    risky = []
    longest = None
    for index in range(1, len(tasks)):
        start = np.asarray(tasks[index - 1]["target"], dtype=float)
        end = np.asarray(tasks[index]["target"], dtype=float)
        clear = segment_clearance(start, end, WAREHOUSE_SHELVES)
        dist = float(np.linalg.norm(end - start))
        if clear < min_clearance:
            risky.append((clear, -dist, index))
        if longest is None or dist > longest[0]:
            longest = (dist, index)
    if risky:
        risky.sort()
        return risky[0][2]
    if len(tasks) < min_nodes and longest:
        return longest[1]
    return None


def _best_route_waypoint(start, end, min_clearance):
    candidates = _route_waypoint_candidates(start, end)
    best = None
    best_score = -float("inf")
    direct_dist = float(np.linalg.norm(end - start))
    for candidate in candidates:
        point = np.asarray(candidate, dtype=float)
        if np.linalg.norm(point - start) < 0.8 or np.linalg.norm(point - end) < 0.8:
            continue
        c1 = segment_clearance(start, point, WAREHOUSE_SHELVES)
        c2 = segment_clearance(point, end, WAREHOUSE_SHELVES)
        clear = min(c1, c2)
        detour = float(np.linalg.norm(point - start) + np.linalg.norm(end - point) - direct_dist)
        score = clear - 0.03 * max(0.0, detour)
        if clear >= min_clearance:
            score += 2.0
        if score > best_score:
            best_score = score
            best = point
    if best is None:
        return None
    safe, _ = ensure_safe_target(best.tolist(), min_clearance=min_clearance)
    return safe


def _route_waypoint_candidates(start, end):
    base = [
        [3.0, 1.2], [7.8, 1.2], [11.2, 1.2], [14.8, 1.2], [18.4, 4.0],
        [18.4, 8.8], [18.4, 14.0], [14.8, 18.8], [11.2, 18.8], [7.8, 18.8],
        [4.0, 18.8], [3.8, 10.0], [7.8, 9.0], [14.2, 9.0], [2.0, 18.8],
    ]
    midpoint = ((np.asarray(start, dtype=float) + np.asarray(end, dtype=float)) / 2.0).tolist()
    projected = [
        [midpoint[0], 1.2],
        [midpoint[0], 18.8],
        [1.2, midpoint[1]],
        [18.8, midpoint[1]],
    ]
    unique = []
    seen = set()
    for point in base + projected:
        safe, _ = ensure_safe_target(point)
        key = (round(safe[0], 2), round(safe[1], 2))
        if key not in seen:
            seen.add(key)
            unique.append(safe)
    return unique


def _all_segments_clear(tasks, min_clearance):
    for index in range(1, len(tasks)):
        start = np.asarray(tasks[index - 1]["target"], dtype=float)
        end = np.asarray(tasks[index]["target"], dtype=float)
        if segment_clearance(start, end, WAREHOUSE_SHELVES) < min_clearance:
            return False
    return True


def _renumber_linear_tasks(tasks):
    for index, task in enumerate(tasks, start=1):
        task["id"] = index
        task["depends_on"] = [] if index == 1 else [index - 1]


def ensure_safe_target(target, min_clearance=0.8, map_size=20.0):
    original = np.asarray([float(target[0]), float(target[1])], dtype=float)
    pos = np.clip(original, 0.0, map_size)
    wall_clearance = min(pos[0], pos[1], map_size - pos[0], map_size - pos[1])
    if clearance(pos, WAREHOUSE_SHELVES) >= min_clearance and wall_clearance >= 0.0:
        return [float(pos[0]), float(pos[1])], bool(np.linalg.norm(pos - original) > 1e-9)

    rect = nearest_obstacle(pos, WAREHOUSE_SHELVES)
    x1, y1, x2, y2 = rect["x1"], rect["y1"], rect["x2"], rect["y2"]
    candidates = [
        [x1 - min_clearance, pos[1]],
        [x2 + min_clearance, pos[1]],
        [pos[0], y1 - min_clearance],
        [pos[0], y2 + min_clearance],
        [x1 - min_clearance, y1 - min_clearance],
        [x1 - min_clearance, y2 + min_clearance],
        [x2 + min_clearance, y1 - min_clearance],
        [x2 + min_clearance, y2 + min_clearance],
    ]
    valid = []
    for candidate in candidates:
        cand = np.clip(np.asarray(candidate, dtype=float), 0.0, map_size)
        cand_wall_clearance = min(cand[0], cand[1], map_size - cand[0], map_size - cand[1])
        if clearance(cand, WAREHOUSE_SHELVES) >= min_clearance and cand_wall_clearance >= 0.0:
            valid.append(cand)
    if valid:
        pos = min(valid, key=lambda item: float(np.linalg.norm(item - original)))
    return [float(pos[0]), float(pos[1])], bool(np.linalg.norm(pos - original) > 1e-9)


def parse_tasks_from_instruction(instruction):
    points = re.findall(r"\(?\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*\)?", instruction)
    if not points:
        return []
    tasks = []
    for index, (x, y) in enumerate(points, start=1):
        tasks.append({
            "id": index,
            "type": "Navigate",
            "target": [float(x), float(y)],
            "desc": f"Navigate to ({x}, {y})",
            "depends_on": [] if index == 1 else [index - 1],
        })
    return tasks


def save_run_config(config, out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / "run_config.json"
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    return path
