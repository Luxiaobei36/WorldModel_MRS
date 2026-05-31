"""TCP JSON-lines bridge for robot telemetry and task dispatch.

This module is intentionally independent from the training loop. It shows the
deployment boundary: an OpenHarmony terminal or a SoftBus-side adapter can send
robot status to this bridge and receive the current DAG/task payload without
changing the algorithm evaluation code.
"""

from __future__ import annotations

import argparse
import json
import socket
import socketserver
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


JsonDict = dict[str, Any]


def now_ms() -> int:
    return int(time.time() * 1000)


def make_envelope(msg_type: str, payload: JsonDict | None = None, **extra: Any) -> JsonDict:
    envelope: JsonDict = {
        "type": msg_type,
        "timestamp_ms": now_ms(),
        "payload": payload or {},
    }
    envelope.update(extra)
    return envelope


def load_tasks(path: str | None) -> list[JsonDict]:
    if not path:
        return []
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return list(data.get("tasks") or data.get("task_dag") or [])
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported task file format: {path}")


@dataclass
class BridgeState:
    tasks: list[JsonDict] = field(default_factory=list)
    robot_states: dict[str, JsonDict] = field(default_factory=dict)
    acknowledgements: list[JsonDict] = field(default_factory=list)

    def active_robots(self, stale_after_ms: int = 5000) -> int:
        cutoff = now_ms() - stale_after_ms
        return sum(1 for state in self.robot_states.values() if state.get("timestamp_ms", 0) >= cutoff)

    def handle(self, message: JsonDict) -> JsonDict:
        msg_type = str(message.get("type") or "").lower()
        robot_id = str(message.get("robot_id") or message.get("device_id") or "unknown")
        payload = message.get("payload") if isinstance(message.get("payload"), dict) else {}

        if msg_type in {"heartbeat", "telemetry", "status"}:
            self.robot_states[robot_id] = {
                "robot_id": robot_id,
                "timestamp_ms": now_ms(),
                "last_type": msg_type,
                "payload": payload,
            }
            return make_envelope(
                "ack",
                {
                    "status": "ok",
                    "active_robots": self.active_robots(),
                    "task_count": len(self.tasks),
                    "next_task": self.tasks[0] if self.tasks else None,
                },
                robot_id=robot_id,
            )

        if msg_type == "task_request":
            return make_envelope(
                "task_dispatch",
                {
                    "tasks": self.tasks,
                    "task_count": len(self.tasks),
                    "active_robots": self.active_robots(),
                },
                robot_id=robot_id,
            )

        if msg_type == "task_ack":
            record = {
                "robot_id": robot_id,
                "timestamp_ms": now_ms(),
                "task_id": payload.get("task_id"),
                "status": payload.get("status", "received"),
            }
            self.acknowledgements.append(record)
            return make_envelope("ack", {"status": "recorded", "ack": record}, robot_id=robot_id)

        if msg_type == "snapshot_request":
            return make_envelope(
                "bridge_snapshot",
                {
                    "active_robots": self.active_robots(),
                    "robots": list(self.robot_states.values()),
                    "acknowledgements": self.acknowledgements[-20:],
                    "task_count": len(self.tasks),
                },
            )

        return make_envelope(
            "error",
            {
                "status": "unsupported_type",
                "accepted_types": ["heartbeat", "telemetry", "status", "task_request", "task_ack", "snapshot_request"],
            },
            robot_id=robot_id,
        )


class JsonLineHandler(socketserver.StreamRequestHandler):
    state: BridgeState

    def handle(self) -> None:
        peer = f"{self.client_address[0]}:{self.client_address[1]}"
        while True:
            line = self.rfile.readline()
            if not line:
                return
            try:
                message = json.loads(line.decode("utf-8"))
                if not isinstance(message, dict):
                    raise ValueError("message must be a JSON object")
                response = self.state.handle(message)
            except Exception as exc:  # Keep bridge alive for the next message.
                response = make_envelope("error", {"status": "bad_message", "detail": str(exc)}, peer=peer)
            self.wfile.write((json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8"))


def build_server(host: str, port: int, state: BridgeState) -> socketserver.ThreadingTCPServer:
    class Handler(JsonLineHandler):
        pass

    Handler.state = state
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    return socketserver.ThreadingTCPServer((host, port), Handler)


def send_probe(host: str, port: int, message: JsonDict, timeout: float = 2.0) -> JsonDict:
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.sendall((json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8"))
        data = sock.recv(65536)
    return json.loads(data.decode("utf-8"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optional robot communication bridge")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--task-file", help="JSON file containing tasks or a run_config with tasks")
    parser.add_argument("--probe", action="store_true", help="send a local telemetry probe instead of serving")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.probe:
        response = send_probe(
            args.host,
            args.port,
            make_envelope(
                "telemetry",
                {"pos": [1.0, 1.0], "battery": 0.91, "load": 0.2},
                robot_id="ohos-demo-robot",
            ),
        )
        print(json.dumps(response, ensure_ascii=False, indent=2))
        return

    state = BridgeState(tasks=load_tasks(args.task_file))
    with build_server(args.host, args.port, state) as server:
        print(f"Robot communication bridge listening on {args.host}:{args.port}")
        print(f"Loaded {len(state.tasks)} task nodes")
        server.serve_forever()


if __name__ == "__main__":
    main()
