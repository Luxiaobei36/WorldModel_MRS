import argparse
import csv
import json
from pathlib import Path


def read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_csv_optional(path):
    return read_csv(path) if path.exists() else []


def to_number(value):
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return value


def normalize_rows(rows):
    normalized = []
    for row in rows:
        normalized.append({key: to_number(value) for key, value in row.items()})
    return normalized


def build_payload(summary, history, trajectories, config, reward_search, deployment_replay=None, deployment_replays=None):
    return {
        "summary": summary,
        "history": history,
        "trajectories": trajectories,
        "config": config,
        "reward_search": reward_search,
        "deployment_replay": deployment_replay or {},
        "deployment_replays": deployment_replays or [],
    }


def infer_agent_count(config):
    agents = config.get("agents")
    if isinstance(agents, list) and agents:
        return len(agents)
    ids = set()
    for task in config.get("tasks", []):
        for agent_id in task.get("required_agents", []) or []:
            try:
                ids.add(int(agent_id))
            except (TypeError, ValueError):
                pass
    return max(ids) + 1 if ids else 3


def experiment_label(config, results_dir):
    warehouse = config.get("warehouse_map", {}) or {}
    warehouse_name = warehouse.get("name") or warehouse.get("source") or results_dir.name
    labels = {
        "flow_warehouse": "通道型基准仓库",
        "production_warehouse": "收发货分区仓库",
        "dense_warehouse": "高密度压力仓库",
    }
    task_count = len(config.get("tasks", []) or [])
    agent_count = infer_agent_count(config)
    warehouse_label = labels.get(warehouse_name, str(warehouse_name).replace("\\", "/").split("/")[-1])
    return f"{warehouse_label} · {agent_count}机器人 · {task_count}节点"


def load_results_payload(results_dir):
    summary = normalize_rows(read_csv(results_dir / "summary.csv"))
    history = normalize_rows(read_csv(results_dir / "history.csv"))
    trajectories = json.loads((results_dir / "trajectories.json").read_text(encoding="utf-8"))
    reward_search = normalize_rows(read_csv_optional(results_dir / "reward_search.csv"))
    deployment_path = results_dir / "deployment_replay.json"
    deployment_replay = json.loads(deployment_path.read_text(encoding="utf-8")) if deployment_path.exists() else {}
    deployment_replays = []
    replay_dir = results_dir / "deployment_replays"
    if replay_dir.exists():
        for replay_path in sorted(replay_dir.glob("*.json")):
            deployment_replays.append(json.loads(replay_path.read_text(encoding="utf-8")))
    deployment_replays.sort(key=lambda replay: 0 if replay.get("scenario_id") == "retask_inspection" else 1)
    if not deployment_replays and deployment_replay:
        deployment_replays = [deployment_replay]
    config_path = results_dir / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {"tasks": []}
    return build_payload(summary, history, trajectories, config, reward_search, deployment_replay, deployment_replays)


def build_data_script(payload):
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"window.DASHBOARD_DATA={data};\n".replace("</script>", "<\\/script>")


def build_html(data_script_name=None, inline_data_script=None, page_mode="full", nav_target=None):
    if inline_data_script is not None:
        data_tag = f"<script>{inline_data_script}</script>"
    else:
        data_tag = f'<script src="{data_script_name}"></script>'
    nav_label = "查看实验数据" if page_mode == "demo" else "返回现场演示"
    nav_target = nav_target or ("dashboard_experiments.html" if page_mode == "demo" else "dashboard_showcase.html")
    page_label = "现场演示" if page_mode == "demo" else ("实验数据" if page_mode == "experiment" else "完整面板")
    extra_nav = ""
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>多机器人协同任务调度实验面板</title>
  <style>
    :root {{
      --bg: #f3f6fa;
      --panel: #ffffff;
      --panel-soft: #f8fafc;
      --ink: #172033;
      --muted: #64748b;
      --line: #d8e0ea;
      --line-strong: #b9c6d6;
      --blue: #2563eb;
      --red: #dc2626;
      --orange: #f59e0b;
      --green: #059669;
      --teal: #0f766e;
      --shadow: 0 14px 34px rgba(15, 23, 42, .08);
      --shadow-soft: 0 8px 18px rgba(15, 23, 42, .055);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background:
        linear-gradient(180deg, #edf3f8 0, #f8fafc 340px, var(--bg) 100%);
      color: var(--ink);
      font-family: Arial, "Microsoft YaHei", sans-serif;
      letter-spacing: 0;
    }}
    body::before {{
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      background:
        linear-gradient(90deg, rgba(15, 118, 110, .06), transparent 32%, rgba(37, 99, 235, .05) 100%);
      border-top: 4px solid rgba(15, 118, 110, .72);
    }}
    header {{
      position: sticky;
      top: 0;
      z-index: 10;
      padding: 10px 18px 9px;
      border-bottom: 1px solid rgba(216, 224, 234, .88);
      background: rgba(255, 255, 255, .88);
      backdrop-filter: blur(16px);
      box-shadow: 0 8px 24px rgba(15, 23, 42, .045);
    }}
    .header-row {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 18px;
    }}
    h1 {{ margin: 0 0 3px; font-size: 19px; font-weight: 760; color: #111827; }}
    .sub {{ color: var(--muted); font-size: 12px; }}
    .header-tags {{
      display: flex;
      align-items: center;
      justify-content: flex-end;
      gap: 8px;
      flex-wrap: wrap;
    }}
    .header-tags span {{
      border: 1px solid rgba(15, 118, 110, .2);
      border-radius: 999px;
      background: rgba(240, 253, 250, .86);
      color: #0f766e;
      padding: 4px 8px;
      font-size: 11px;
      font-weight: 700;
    }}
    .header-actions {{
      display: flex;
      justify-content: flex-end;
      gap: 8px;
      margin-top: 10px;
    }}
    .nav-button {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-height: 34px;
      border: 1px solid #b9c6d6;
      border-radius: 8px;
      background: #ffffff;
      color: #172033;
      text-decoration: none;
      font-size: 13px;
      font-weight: 800;
      padding: 0 12px;
      box-shadow: var(--shadow-soft);
    }}
    .nav-button.primary {{
      border-color: rgba(37, 99, 235, .36);
      background: #eff6ff;
      color: #175cd3;
    }}
    main {{
      display: grid;
      grid-template-columns: 460px minmax(0, 1fr);
      gap: 12px;
      padding: 12px;
      align-items: start;
      position: relative;
      z-index: 1;
    }}
    section {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 12px;
      min-width: 0;
      box-shadow: var(--shadow-soft);
    }}
    h2 {{
      margin: 0 0 9px;
      font-size: 14px;
      color: #111827;
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    h2::before {{
      content: "";
      width: 4px;
      height: 15px;
      border-radius: 999px;
      background: var(--teal);
    }}
    .task {{
      border: 1px solid rgba(37, 99, 235, .18);
      border-left: 4px solid var(--blue);
      padding: 11px 12px;
      margin-bottom: 10px;
      background: linear-gradient(180deg, #ffffff 0, #f7fbff 100%);
      border-radius: 8px;
      box-shadow: 0 6px 14px rgba(37, 99, 235, .045);
    }}
    .task strong {{ display: block; font-size: 13px; margin-bottom: 5px; }}
    .task span {{ color: var(--muted); font-size: 12px; }}
    .arrow {{ text-align: center; color: #94a3b8; margin: -2px 0 8px; }}
    .top-panel {{
      grid-column: 1;
      grid-row: 1;
      border-top: 3px solid rgba(15, 118, 110, .72);
      max-height: calc(100vh - 88px);
      overflow: auto;
    }}
    .control-panel {{
      grid-column: 1 / -1;
      background: linear-gradient(180deg, #ffffff 0, #fbfdff 100%);
    }}
    .control-grid {{
      display: grid;
      grid-template-columns: 240px minmax(430px, 1fr);
      gap: 14px;
      align-items: start;
    }}
    .top-block {{
      min-width: 0;
    }}
    .instruction-box {{
      border: 1px solid var(--line);
      border-radius: 9px;
      background: #f8fafc;
      padding: 8px 10px;
      margin-bottom: 8px;
      color: var(--ink);
      font-size: 12px;
      line-height: 1.45;
      max-height: 72px;
      overflow: auto;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, .9);
    }}
    .dag-heading {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 8px;
    }}
    .dag-heading h2 {{
      margin-bottom: 0;
      white-space: nowrap;
    }}
    .dag-heading .table-hint {{
      margin: 0;
      text-align: right;
    }}
    #taskDag {{
      display: flex;
      align-items: stretch;
      gap: 8px;
      overflow-x: auto;
      padding-bottom: 2px;
    }}
    #taskDag .task {{
      flex: 0 0 160px;
      margin-bottom: 0;
      padding: 8px 9px;
    }}
    #taskDag .arrow {{
      flex: 0 0 auto;
      display: flex;
      align-items: center;
      margin: 0;
      font-size: 12px;
    }}
    .method-note {{
      color: var(--muted);
      font-size: 11px;
      line-height: 1.4;
      margin-top: -4px;
    }}
    .warehouse-switch {{
      display: grid;
      grid-template-columns: 1fr 170px;
      gap: 8px;
      align-items: center;
      border: 1px solid rgba(15, 118, 110, .18);
      background: #f8fffd;
      border-radius: 10px;
      padding: 9px 10px;
      margin-bottom: 9px;
    }}
    .warehouse-switch span {{
      display: block;
      color: #0f766e;
      font-size: 11px;
      font-weight: 800;
      margin-bottom: 2px;
    }}
    .warehouse-switch strong {{
      display: block;
      color: #172033;
      font-size: 12px;
      line-height: 1.35;
    }}
    .warehouse-select {{
      width: 100%;
      min-height: 34px;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      background: #ffffff;
      color: #172033;
      font-size: 12px;
      font-weight: 700;
      padding: 0 8px;
    }}
    .mission-banner {{
      border: 1px solid rgba(15, 118, 110, .34);
      border-left: 7px solid var(--teal);
      border-radius: 12px;
      background: linear-gradient(180deg, #dffcf6 0, #f7fffd 58%, #ffffff 100%);
      padding: 14px 14px 13px;
      margin-bottom: 11px;
      box-shadow: 0 10px 24px rgba(15, 118, 110, .11);
    }}
    .mission-banner .eyebrow {{
      color: #0f766e;
      font-size: 11px;
      font-weight: 800;
      margin-bottom: 3px;
    }}
    .mission-banner .title {{
      color: #0f3f3b;
      font-size: 22px;
      font-weight: 800;
      line-height: 1.2;
      margin-bottom: 7px;
    }}
    .mission-banner .desc {{
      color: #334155;
      font-size: 13px;
      line-height: 1.5;
    }}
    .mission-meta {{
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
      margin-top: 8px;
    }}
    .mission-meta span {{
      display: inline-flex;
      align-items: center;
      min-height: 20px;
      border: 1px solid rgba(15, 118, 110, .18);
      border-radius: 999px;
      background: #ffffff;
      color: #0f766e;
      padding: 0 8px;
      font-size: 11px;
      font-weight: 800;
    }}
    .dispatch-grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 8px;
      align-items: start;
      margin-bottom: 10px;
    }}
    .generation-box {{
      border: 0;
      border-radius: 0;
      background: transparent;
      padding: 0;
      box-shadow: none;
    }}
    .generation-box h2 {{
      display: none;
    }}
    .generation-flow {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 5px;
      margin: 7px 0;
    }}
    .generation-step {{
      display: grid;
      grid-template-columns: 22px 1fr;
      gap: 6px;
      align-items: center;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      padding: 6px;
      font-size: 11px;
    }}
    .generation-step .dot {{
      width: 20px;
      height: 20px;
      display: grid;
      place-items: center;
      border-radius: 50%;
      background: #eff6ff;
      color: #2563eb;
      font-weight: 800;
      font-size: 11px;
    }}
    .generation-step span {{
      color: var(--muted);
      font-size: 11px;
    }}
    .generation-step > span {{
      display: none;
    }}
    .deploy-metrics {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px;
    }}
    .deploy-metric {{
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      padding: 6px 7px;
    }}
    .deploy-metric .label {{
      font-size: 11px;
    }}
    .deploy-metric .value {{
      font-size: 15px;
    }}
    .quick-charts {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }}
    .quick-charts .chart {{
      height: 174px;
      margin-bottom: 0;
    }}
    .reward-toolbar {{
      display: grid;
      grid-template-columns: 96px minmax(0, 1fr);
      gap: 8px;
      align-items: center;
      margin: -2px 0 7px;
    }}
    .reward-toolbar span {{
      color: var(--muted);
      font-size: 11px;
      font-weight: 800;
    }}
    .reward-toolbar select {{
      margin-bottom: 0;
    }}
    .insight-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-top: 10px;
    }}
    .insight-card {{
      min-height: 96px;
      border: 1px solid rgba(37, 99, 235, .18);
      border-radius: 10px;
      background:
        linear-gradient(135deg, rgba(239, 246, 255, .92) 0, rgba(255, 255, 255, .96) 58%, rgba(236, 253, 245, .82) 100%);
      box-shadow: 0 10px 24px rgba(15, 23, 42, .06);
      padding: 11px 12px;
      box-sizing: border-box;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      position: relative;
      overflow: hidden;
    }}
    .insight-card::after {{
      content: "";
      position: absolute;
      right: -32px;
      top: -42px;
      width: 96px;
      height: 96px;
      border: 1px solid rgba(37, 99, 235, .13);
      transform: rotate(28deg);
    }}
    .insight-card span {{
      color: #1d4ed8;
      font-size: 11px;
      font-weight: 900;
      letter-spacing: .02em;
    }}
    .insight-card strong {{
      margin-top: 6px;
      color: #0f172a;
      font-size: 26px;
      line-height: 1;
      font-weight: 860;
    }}
    .insight-card p {{
      margin: 6px 0 0;
      color: #475569;
      font-size: 11.5px;
      line-height: 1.42;
    }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 14px;
    }}
    .card {{
      border: 1px solid var(--line);
      border-radius: 9px;
      padding: 12px;
      background: linear-gradient(180deg, #ffffff 0, #f8fafc 100%);
      box-shadow: 0 7px 18px rgba(15, 23, 42, .05);
    }}
    .label {{ color: var(--muted); font-size: 12px; font-weight: 700; }}
    .value {{ margin-top: 5px; font-size: 21px; font-weight: 760; color: #111827; }}
    .mini {{
      color: var(--muted);
      font-size: 11px;
      margin-top: 4px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    canvas {{
      width: 100%;
      background: #fcfdff;
      border: 1px solid var(--line);
      border-radius: 10px;
      box-shadow: 0 8px 20px rgba(15, 23, 42, .055);
    }}
    .chart {{ height: 210px; margin-bottom: 6px; }}
    .map {{ height: 440px; }}
    .chart-caption {{
      margin: 0 0 12px;
      color: var(--muted);
      font-size: 11px;
      line-height: 1.45;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }}
    th, td {{
      border-bottom: 1px solid var(--line);
      padding: 8px 7px;
      text-align: left;
      vertical-align: top;
    }}
    th {{
      color: #475569;
      font-weight: 740;
      white-space: nowrap;
      background: #f8fafc;
    }}
    td {{ white-space: normal; }}
    tbody tr:hover td {{ background: #f9fbff; }}
    .table-scroll {{
      max-height: 250px;
      overflow: auto;
      border: 1px solid var(--line);
      border-radius: 10px;
      background: #fff;
    }}
    .table-scroll table th {{
      position: sticky;
      top: 0;
      z-index: 1;
      background: #f8fafc;
    }}
    .compact-table {{
      font-size: 11px;
    }}
    .compact-table th,
    .compact-table td {{
      padding: 6px 7px;
      white-space: nowrap;
    }}
    .compact-table td.text-cell {{
      min-width: 220px;
      max-width: 320px;
      white-space: normal;
      line-height: 1.35;
    }}
    .clamp {{
      display: -webkit-box;
      -webkit-line-clamp: 2;
      line-clamp: 2;
      -webkit-box-orient: vertical;
      overflow: hidden;
    }}
    .table-hint {{
      margin: -4px 0 8px;
      color: var(--muted);
      font-size: 11px;
      line-height: 1.4;
    }}
    .assignment-block {{
      margin-top: 8px;
    }}
    .assignment-block h2,
    .assignment-block .table-hint {{
      display: none;
    }}
    .assignment-block .table-scroll {{
      max-height: 170px;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      min-height: 20px;
      padding: 2px 7px;
      border-radius: 999px;
      border: 1px solid var(--line);
      background: #f8fafc;
      font-size: 11px;
      font-weight: 700;
      line-height: 1;
    }}
    .badge.ok {{ color: #087443; background: #ecfdf3; border-color: #abefc6; }}
    .badge.warn {{ color: #9a3412; background: #fff7ed; border-color: #fdba74; }}
    .badge.info {{ color: #175cd3; background: #eff8ff; border-color: #b2ddff; }}
    .selected-row td {{ background: #edf6ff; }}
    .overview {{
      grid-column: 1 / -1;
    }}
    .demo-panel {{
      grid-column: 2 / -1;
      grid-row: 1;
      border-top: 3px solid rgba(37, 99, 235, .72);
      min-height: calc(100vh - 88px);
    }}
    .demo-grid {{
      display: grid;
      grid-template-columns: minmax(0, 1fr) 258px;
      gap: 10px;
      align-items: stretch;
    }}
    .replay-canvas {{
      height: min(74vh, 720px);
    }}
    .demo-side {{
      display: grid;
      gap: 12px;
      align-content: start;
    }}
    .demo-controls {{
      border: 1px solid var(--line);
      border-radius: 10px;
      background: linear-gradient(180deg, #ffffff 0, #f8fafc 100%);
      padding: 9px;
      box-shadow: 0 7px 18px rgba(15, 23, 42, .05);
    }}
    .demo-row {{
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 8px;
      align-items: center;
    }}
    .demo-row select {{
      margin-bottom: 0;
    }}
    .demo-status {{
      min-height: 34px;
      display: flex;
      align-items: center;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #ffffff;
      padding: 0 10px;
      color: var(--ink);
      font-size: 12px;
      font-weight: 700;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .task-input {{
      width: 100%;
      min-height: 58px;
      resize: vertical;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 9px 10px;
      color: var(--ink);
      background: #fff;
      font: 12px/1.45 Arial, sans-serif;
      box-shadow: 0 4px 12px rgba(15, 23, 42, .045);
      box-sizing: border-box;
    }}
    .preset-grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 6px;
      margin: 7px 0;
    }}
    .example-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px;
      margin: 7px 0 6px;
    }}
    .example-button {{
      min-height: 28px;
      border: 1px solid rgba(20, 184, 166, .24);
      border-radius: 8px;
      background: linear-gradient(180deg, #f0fdfa 0, #ffffff 100%);
      color: #0f766e;
      font-size: 11px;
      font-weight: 800;
      text-align: left;
      padding: 5px 7px;
      cursor: pointer;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .example-button:hover {{
      border-color: rgba(20, 184, 166, .48);
      background: #ecfeff;
    }}
    .preset-button {{
      min-height: 30px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      color: var(--ink);
      font-size: 12px;
      font-weight: 700;
      text-align: left;
      padding: 6px 8px;
      cursor: pointer;
    }}
    .preset-button:hover {{
      border-color: rgba(37, 99, 235, .35);
      background: #f8fbff;
    }}
    .preset-button.active {{
      border-color: rgba(37, 99, 235, .55);
      background: #eff6ff;
      color: #1d4ed8;
    }}
    .demo-button {{
      height: 34px;
      border: 1px solid rgba(37, 99, 235, .28);
      border-radius: 8px;
      background: #2563eb;
      color: white;
      font-weight: 700;
      padding: 0 14px;
      cursor: pointer;
    }}
    .demo-button:hover {{ background: #1d4ed8; }}
    .demo-button.full {{
      width: 100%;
      margin-top: 4px;
    }}
    .demo-slider {{
      width: 100%;
      margin: 8px 0 4px;
      accent-color: #2563eb;
    }}
    .demo-readout {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 6px;
      margin-top: 8px;
    }}
    .demo-chip {{
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #ffffff;
      padding: 7px;
    }}
    .demo-chip .label {{
      font-size: 11px;
      color: var(--muted);
    }}
    .demo-chip .value {{
      font-size: 16px;
      margin-top: 4px;
    }}
    .pipeline-list {{
      display: grid;
      gap: 8px;
    }}
    .pipeline-item {{
      border: 1px solid var(--line);
      border-radius: 9px;
      background: #fff;
      padding: 10px 11px;
    }}
    .pipeline-item strong {{
      display: flex;
      justify-content: space-between;
      gap: 10px;
      font-size: 12px;
      color: #111827;
      margin-bottom: 4px;
    }}
    .pipeline-item span {{
      color: var(--muted);
      font-size: 11px;
      line-height: 1.4;
    }}
    .agent-legend {{
      display: grid;
      gap: 6px;
    }}
    .agent-item {{
      display: grid;
      grid-template-columns: 26px 1fr;
      gap: 8px;
      align-items: start;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
      padding: 7px;
    }}
    .agent-marker {{
      width: 20px;
      height: 20px;
      margin-top: 2px;
      border: 2px solid currentColor;
      background: #fff;
    }}
    .agent-marker.r0 {{ border-radius: 50%; color: #2563eb; }}
    .agent-marker.r1 {{ color: #f59e0b; transform: rotate(45deg) scale(.86); }}
    .agent-marker.r2 {{ border-radius: 4px; color: #059669; }}
    .agent-marker.r3 {{ border-radius: 50% 50% 4px 4px; color: #7c3aed; }}
    .agent-marker.r4 {{ border-radius: 4px 50% 50% 4px; color: #0891b2; }}
    .agent-item strong {{
      display: block;
      color: #111827;
      font-size: 12px;
      margin-bottom: 2px;
    }}
    .agent-item span {{
      display: block;
      color: var(--muted);
      font-size: 11px;
      line-height: 1.35;
    }}
    .model-card {{
      border: 1px solid rgba(37, 99, 235, .18);
      border-radius: 10px;
      background: #ffffff;
      padding: 9px 10px;
      box-shadow: 0 7px 18px rgba(15, 23, 42, .045);
    }}
    .model-card strong {{
      display: block;
      color: #111827;
      font-size: 12px;
      margin-bottom: 4px;
    }}
    .model-card span {{
      display: block;
      color: var(--muted);
      font-size: 11px;
      line-height: 1.4;
    }}
    .model-card .param {{
      color: #175cd3;
      font-size: 20px;
      font-weight: 800;
      margin-top: 3px;
    }}
    .snapshot-grid {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 12px;
      align-items: stretch;
    }}
    .snapshot-main {{
      display: none;
    }}
    .kpi-side {{
      display: grid;
      grid-template-columns: 1fr;
      gap: 10px;
      align-content: stretch;
    }}
    .kpi-side .card {{
      min-height: 0;
      display: flex;
      flex-direction: column;
      justify-content: center;
    }}
    .kpi-side .value {{
      font-size: 22px;
    }}
    .metric-side {{
      min-width: 0;
    }}
    .metric-side .table-scroll {{
      max-height: 260px;
    }}
    .metric-note {{
      margin: -4px 0 8px;
      color: var(--muted);
      font-size: 11px;
      line-height: 1.4;
    }}
    .metric-table th,
    .metric-table td {{
      white-space: nowrap;
    }}
    .metric-table td:first-child {{
      font-weight: 700;
    }}
    .analytics {{
      grid-column: 1 / -1;
      display: none;
    }}
    .analytics-grid {{
      display: grid;
      grid-template-columns: minmax(430px, 1.15fr) minmax(300px, .85fr) minmax(330px, .95fr);
      gap: 14px;
      align-items: start;
    }}
    .analytics-block {{
      min-width: 0;
    }}
    .analytics-block h2 {{
      margin-top: 0;
    }}
    .analytics .table-scroll {{
      max-height: 315px;
    }}
    .analytics-block .table-hint {{
      min-height: 32px;
    }}
    .curve-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }}
    .curve-grid .chart {{
      height: 176px;
      margin-bottom: 4px;
    }}
    .curve-grid .chart-caption {{
      margin-bottom: 0;
    }}
    .process {{
      grid-column: 1 / -1;
      display: none;
    }}
    .process-grid {{
      display: grid;
      grid-template-columns: minmax(260px, .7fr) minmax(0, 1.25fr) minmax(320px, 1fr);
      gap: 12px;
      align-items: start;
    }}
    .process-grid > div {{
      min-width: 0;
    }}
    .process-grid .table-hint {{
      min-height: 64px;
    }}
    .process-hint {{
      min-height: 64px;
      margin: -4px 0 8px;
      color: var(--muted);
      font-size: 11px;
      line-height: 1.4;
    }}
    .codebox {{
      border: 1px solid #20304d;
      border-radius: 10px;
      background: #111827;
      color: #e5edf6;
      height: 280px;
      min-height: 280px;
      max-height: 280px;
      overflow: auto;
      padding: 12px;
      font: 12px/1.45 Consolas, "Courier New", monospace;
      white-space: pre-wrap;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, .05), 0 8px 20px rgba(15, 23, 42, .08);
    }}
    .code-meta {{
      color: var(--muted);
      font-size: 11px;
      min-height: 18px;
      margin: -4px 0 8px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .wm-list {{
      display: grid;
      gap: 7px;
      height: 280px;
      max-height: 280px;
      overflow: auto;
    }}
    .process-grid .table-scroll {{
      height: 280px;
      max-height: 280px;
    }}
    .wm-item {{
      border: 1px solid var(--line);
      border-radius: 9px;
      padding: 9px 10px;
      background: linear-gradient(180deg, #ffffff 0, #f8fafc 100%);
      box-shadow: 0 6px 14px rgba(15, 23, 42, .045);
    }}
    .wm-head {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }}
    .wm-title {{
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-size: 12px;
      font-weight: 700;
    }}
    .wm-metrics {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 4px;
      margin-top: 6px;
    }}
    .wm-metrics span {{
      min-width: 0;
      border-radius: 6px;
      background: #eef5f7;
      color: var(--muted);
      font-size: 10.5px;
      line-height: 1.2;
      padding: 4px 5px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }}
    .wm-reason {{
      display: -webkit-box;
      -webkit-line-clamp: 1;
      line-clamp: 1;
      -webkit-box-orient: vertical;
      overflow: hidden;
      margin-top: 5px;
      color: var(--muted);
      font-size: 10.5px;
      line-height: 1.35;
    }}
    select {{
      width: 100%;
      height: 34px;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 0 8px;
      margin-bottom: 12px;
      background: white;
      color: var(--ink);
      box-shadow: 0 4px 12px rgba(15, 23, 42, .045);
    }}
    ::selection {{ background: rgba(15, 118, 110, .18); }}
    ::-webkit-scrollbar {{ width: 10px; height: 10px; }}
    ::-webkit-scrollbar-thumb {{ background: #cbd5e1; border-radius: 999px; border: 2px solid #f8fafc; }}
    ::-webkit-scrollbar-track {{ background: #f8fafc; }}
    body.page-demo .control-panel,
    body.page-demo .overview,
    body.page-demo .analytics,
    body.page-demo .process {{
      display: none !important;
    }}
    body.page-experiment .top-panel,
    body.page-experiment .demo-panel {{
      display: none !important;
    }}
    body.page-experiment {{
      background:
        linear-gradient(180deg, #edf8ff 0, #f7fbff 42%, #eef7f3 100%);
    }}
    body.page-experiment::before {{
      background:
        linear-gradient(90deg, rgba(15, 118, 110, .08) 1px, transparent 1px),
        linear-gradient(0deg, rgba(37, 99, 235, .06) 1px, transparent 1px),
        linear-gradient(90deg, rgba(15, 118, 110, .08), transparent 42%, rgba(245, 158, 11, .06));
      background-size: 34px 34px, 34px 34px, auto;
      border-top: 4px solid rgba(37, 99, 235, .72);
    }}
    body.page-experiment header {{
      background: rgba(248, 252, 255, .92);
      border-bottom-color: rgba(37, 99, 235, .18);
    }}
    body.page-experiment main {{
      display: grid;
      grid-template-columns: repeat(12, minmax(0, 1fr));
      gap: 10px;
      max-width: 1460px;
      margin: 0 auto;
      padding: 10px;
    }}
    body.page-experiment section {{
      border-color: rgba(37, 99, 235, .18);
      border-radius: 9px;
      padding: 10px;
      background:
        linear-gradient(180deg, rgba(255, 255, 255, .96) 0, rgba(248, 252, 255, .96) 100%);
      box-shadow: 0 12px 28px rgba(15, 23, 42, .07);
    }}
    body.page-experiment h2 {{
      margin-bottom: 7px;
      font-size: 13px;
      letter-spacing: 0;
    }}
    body.page-experiment h2::before {{
      width: 5px;
      height: 16px;
      background: linear-gradient(180deg, #2563eb, #0f766e);
      box-shadow: 0 0 12px rgba(37, 99, 235, .35);
    }}
    body.page-experiment .control-panel,
    body.page-experiment .overview,
    body.page-experiment .analytics,
    body.page-experiment .process {{
      display: block !important;
      grid-column: 1 / -1;
      margin-bottom: 0;
    }}
    body.page-experiment .control-panel {{
      border-top: 3px solid rgba(37, 99, 235, .72);
    }}
    body.page-experiment .control-grid {{
      grid-template-columns: 260px minmax(0, 1fr);
      gap: 10px;
      align-items: stretch;
    }}
    body.page-experiment .top-block,
    body.page-experiment .analytics-block,
    body.page-experiment .process-grid > div {{
      min-width: 0;
      height: 100%;
    }}
    body.page-experiment .top-block {{
      display: flex;
      flex-direction: column;
      justify-content: flex-start;
    }}
    body.page-experiment .quick-charts {{
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 10px;
    }}
    body.page-experiment .quick-charts .chart {{
      height: 238px;
    }}
    body.page-experiment .snapshot-grid {{
      grid-template-columns: 1fr;
    }}
    body.page-experiment .metric-side .table-scroll {{
      max-height: 230px;
    }}
    body.page-experiment .analytics-grid {{
      grid-template-columns: minmax(420px, 1.08fr) minmax(320px, .86fr) minmax(360px, .96fr);
      gap: 10px;
      align-items: start;
    }}
    body.page-experiment .analytics-block {{
      display: flex;
      flex-direction: column;
      min-height: 0;
      border: 1px solid rgba(37, 99, 235, .14);
      border-radius: 9px;
      padding: 9px;
      background: rgba(255, 255, 255, .72);
    }}
    body.page-experiment .analytics-block .table-hint,
    body.page-experiment .process-grid .table-hint,
    body.page-experiment .process-hint {{
      min-height: 0;
      margin: -2px 0 6px;
      line-height: 1.35;
    }}
    body.page-experiment .analytics .table-scroll,
    body.page-experiment .process-grid .table-scroll {{
      flex: 1;
      max-height: none;
      min-height: 220px;
    }}
    body.page-experiment .curve-grid {{
      flex: 1;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
      align-items: stretch;
    }}
    body.page-experiment .curve-grid > div {{
      display: flex;
      flex-direction: column;
      min-height: 0;
    }}
    body.page-experiment .curve-grid .chart {{
      flex: 0 0 218px;
      height: 218px;
      min-height: 218px;
    }}
    body.page-experiment .chart-caption {{
      margin: 4px 0 0;
      min-height: 0;
      line-height: 1.32;
    }}
    body.page-experiment .cards {{
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 10px;
    }}
    body.page-experiment .card {{
      min-height: 82px;
      padding: 10px;
      border-color: rgba(37, 99, 235, .16);
      background:
        linear-gradient(180deg, #ffffff 0, #f4fbff 100%);
    }}
    body.page-experiment .process-grid {{
      grid-template-columns: minmax(300px, .78fr) minmax(430px, 1.12fr) minmax(360px, .95fr);
      gap: 10px;
      align-items: stretch;
    }}
    body.page-experiment .process-grid > div {{
      display: flex;
      flex-direction: column;
      border: 1px solid rgba(37, 99, 235, .14);
      border-radius: 9px;
      padding: 9px;
      background: rgba(255, 255, 255, .72);
      min-height: 326px;
    }}
    body.page-experiment .wm-list,
    body.page-experiment .codebox {{
      flex: 1;
      height: auto;
      min-height: 310px;
      max-height: none;
    }}
    body.page-experiment .codebox {{
      border-color: #17355f;
      background:
        linear-gradient(180deg, #0b1220 0, #111827 100%);
    }}
    body.page-experiment .table-scroll {{
      border-radius: 8px;
    }}
    body.page-experiment .summary-scroll {{
      height: 238px;
      min-height: 238px;
      max-height: 238px;
      overflow-y: auto;
      overflow-x: hidden;
    }}
    body.page-experiment .summary-scroll table {{
      width: 100%;
      min-width: 0;
      table-layout: fixed;
    }}
    body.page-experiment .summary-scroll th,
    body.page-experiment .summary-scroll td {{
      white-space: normal;
      word-break: break-word;
      line-height: 1.24;
      padding: 5px 5px;
    }}
    body.page-experiment table {{
      font-size: 11.5px;
    }}
    body.page-experiment th,
    body.page-experiment td {{
      padding: 6px 7px;
      vertical-align: middle;
    }}
    body.page-experiment th {{
      background: #eef6ff;
      color: #1e3a5f;
    }}
    body.page-experiment .badge {{
      min-height: 18px;
      padding: 1px 6px;
    }}
    body.page-experiment .overview,
    body.page-experiment .analytics,
    body.page-experiment .process {{
      margin-bottom: 0;
    }}
    @media (max-width: 1100px) {{
      main {{ grid-template-columns: 1fr; }}
      .dispatch-grid {{ grid-template-columns: 1fr; }}
      .control-grid {{ grid-template-columns: 1fr; }}
      .quick-charts {{ grid-template-columns: 1fr; }}
      .demo-panel {{ grid-column: auto; }}
      .demo-grid {{ grid-template-columns: 1fr; }}
      .overview {{ grid-column: auto; }}
      .snapshot-grid {{ grid-template-columns: 1fr; }}
      .kpi-side {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .analytics {{ grid-column: auto; }}
      .analytics-grid {{ grid-template-columns: 1fr; }}
      .curve-grid {{ grid-template-columns: 1fr; }}
      .process-grid {{ grid-template-columns: 1fr; }}
      .cards {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .map {{ height: 420px; }}
      .header-row {{ align-items: flex-start; flex-direction: column; }}
      .header-tags {{ justify-content: flex-start; }}
      .header-actions {{ justify-content: flex-start; }}
      .warehouse-switch {{ grid-template-columns: 1fr; }}
      .insight-grid {{ grid-template-columns: 1fr; }}
      body.page-experiment .control-grid {{ grid-template-columns: 1fr; }}
      body.page-experiment .quick-charts {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      body.page-experiment .quick-charts .chart {{ height: 220px; }}
    }}
    @media (max-width: 760px) {{
      .example-grid {{ grid-template-columns: 1fr; }}
      body.page-experiment .quick-charts {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body class="page-{page_mode}">
  <header>
    <div class="header-row">
      <div>
        <h1>基于 LLM 与世界模型的多机器人协同任务调度实验面板</h1>
        <div class="sub">{page_label} · 语义感知层 · 增强转换层 · 物理执行层</div>
      </div>
      <div>
        <div class="header-tags">
          <span>LLM DAG</span>
          <span>Reward Search</span>
          <span>World Model Check</span>
        </div>
        <div class="header-actions">
          <a class="nav-button primary" href="{nav_target}">{nav_label}</a>
          {extra_nav}
        </div>
      </div>
    </div>
  </header>
  <main>
    <section class="top-panel">
      <h2>任务发布与子任务生成</h2>
      <div class="mission-banner" id="missionBanner"></div>
      <div class="warehouse-switch">
        <div>
          <span>仓库模型</span>
          <strong id="warehouseHint">选择仓库后只展示该仓库内同类任务 checkpoint。</strong>
        </div>
        <select id="warehouseSelect" class="warehouse-select"></select>
      </div>
      <div class="dispatch-grid">
        <div>
          <textarea id="taskInput" class="task-input" placeholder="输入或选择一个同类仓储导航任务"></textarea>
          <div class="example-grid" id="taskExamples"></div>
          <div class="preset-grid" id="presetTasks"></div>
          <button class="demo-button full" id="executeTaskBtn" type="button">执行分配</button>
          <div class="method-note" id="dispatchHint">复用已训练 MAPPO checkpoint，点击后现场生成子任务 DAG、分配表和部署推理动图。</div>
        </div>
        <div class="generation-box">
          <h2>生成过程</h2>
          <div class="generation-flow" id="generationSteps"></div>
          <div class="deploy-metrics" id="deployMetrics"></div>
        </div>
      </div>
      <div class="dag-heading">
        <h2>现场生成子任务 DAG</h2>
        <div class="table-hint" id="dagSource"></div>
      </div>
      <div id="taskDag"></div>
      <div class="assignment-block">
        <h2>异构机器人子任务分配</h2>
        <div class="table-hint">按任务目标、机器人能力和已训练策略 checkpoint 生成部署分配表。</div>
        <div class="table-scroll">
          <table id="assignmentTable" class="compact-table"></table>
        </div>
      </div>
    </section>
    <section class="demo-panel">
      <h2>整体任务部署动图</h2>
      <div class="demo-grid">
        <div>
          <canvas id="replayCanvas" class="replay-canvas" width="940" height="720"></canvas>
          <p class="chart-caption">优先展示训练完成后的部署推理轨迹：新任务 DAG 发布后，加载已有 MAPPO checkpoint，按子任务连续执行；仿真步长 dt=0.1s，页面播放为现场加速。</p>
        </div>
        <div class="demo-side">
          <div class="demo-controls">
            <h2>播放控制</h2>
            <div class="demo-row">
              <div class="demo-status" id="replayStatus">整体 DAG 推理轨迹</div>
              <button class="demo-button" id="replayPlayBtn" type="button">播放</button>
            </div>
            <input id="replaySlider" class="demo-slider" type="range" min="0" max="0" value="0" />
            <div class="demo-readout">
              <div class="demo-chip"><div class="label">执行时间</div><div class="value" id="simTimeCard">待执行</div></div>
              <div class="demo-chip"><div class="label">执行进度</div><div class="value" id="frameCard">待执行</div></div>
              <div class="demo-chip"><div class="label">当前节点</div><div class="value" id="targetCard">待执行</div></div>
              <div class="demo-chip"><div class="label">目标距离</div><div class="value" id="distCard">待执行</div></div>
            </div>
          </div>
          <div class="demo-controls">
            <h2>异构机器人队列</h2>
            <div class="agent-legend" id="agentLegend"></div>
          </div>
          <div class="model-card" id="modelCard"></div>
        </div>
      </div>
    </section>
    <section class="control-panel">
      <div class="control-grid">
        <div class="top-block">
          <h2>实验任务</h2>
          <select id="experimentSelect"></select>
          <div class="method-note" id="experimentNote">同一页面切换三机器人、生产仓和五机器人实验数据。</div>
          <h2>方法选择</h2>
          <select id="methodSelect"></select>
          <div class="method-note">切换方法后，地图、训练曲线、奖励搜索和物理校验会同步更新。</div>
        </div>
        <div class="top-block quick-charts">
          <canvas id="barChart" class="chart" width="640" height="260"></canvas>
          <canvas id="safetyChart" class="chart" width="640" height="260"></canvas>
        </div>
      </div>
      <div class="insight-grid">
        <div class="insight-card">
          <span>世界模型物理拦截</span>
          <strong id="wmInterceptionValue">--</strong>
          <p id="wmInterceptionMini">训练前短时域物理想象，标记越界、碰撞、穿障和低安全裕度候选。</p>
        </div>
        <div class="insight-card">
          <span>长程 DAG 稀疏奖励</span>
          <strong id="dagSparseValue">--</strong>
          <p id="dagSparseMini">把长任务拆成连续子目标，让奖励反馈从“终点一次成功”变成逐段可学习。</p>
        </div>
        <div class="insight-card">
          <span>奖励候选容错池</span>
          <strong id="candidateToleranceValue">--</strong>
          <p id="candidateToleranceMini">多候选搜索保留边界可用样本，为 Reflection 提供替代方案。</p>
        </div>
      </div>
    </section>
    <section class="overview">
      <div class="snapshot-grid">
        <div class="snapshot-main">
          <canvas id="mapCanvas" class="map" width="900" height="620"></canvas>
          <p class="chart-caption">Final task snapshot 表示所选方法在最后一个子任务中的起点、终点、目标点和障碍物位置；它不是完整轨迹回放，而是最终执行状态摘要。</p>
        </div>
        <div class="metric-side">
          <h2>DAG 指标对比</h2>
          <div class="metric-note">ΣASE 为完整 DAG 各子任务 ASE 之和；Vanilla-Eureka 不做 DAG 分解，作为无分解基线单独展示。</div>
          <div class="table-scroll">
            <table id="metricCompareTable" class="compact-table metric-table"></table>
          </div>
        </div>
      </div>
    </section>
    <section class="analytics">
      <div class="analytics-grid">
        <div class="analytics-block">
          <h2>训练曲线</h2>
          <div class="curve-grid">
            <div>
              <canvas id="rewardChart" class="chart" width="700" height="260"></canvas>
              <p class="chart-caption">Reward：每个环境步的奖励值；浅线为原始值，深线为滑动平均。</p>
            </div>
            <div>
              <canvas id="completionChart" class="chart" width="700" height="260"></canvas>
              <p class="chart-caption">Completion Score = 1 - 平均目标距离 / 20，越接近 100% 越好。</p>
            </div>
          </div>
        </div>
        <div class="analytics-block">
          <h2>实验汇总</h2>
          <div class="table-hint">按方法与子任务展示成功率、完成度、违规率和候选数量。</div>
          <div class="table-scroll summary-scroll">
            <table id="summaryTable"></table>
          </div>
        </div>
        <div class="analytics-block">
          <h2>Eureka 奖励搜索</h2>
          <div class="table-hint" id="rewardSearchHint"></div>
          <div class="reward-toolbar">
            <span>任务筛选</span>
            <select id="rewardTaskSelect"></select>
          </div>
          <div class="table-scroll">
            <table id="rewardSearchTable"></table>
          </div>
        </div>
      </div>
    </section>
    <section class="process">
      <h2>Eureka + 世界模型过程展示</h2>
      <div class="cards">
        <div class="card"><div class="label">候选预算</div><div class="value" id="candidateCard">--</div><div class="mini" id="candidateMini">--</div></div>
        <div class="card"><div class="label">风险预警</div><div class="value" id="wmRejectCard">--</div><div class="mini" id="wmRejectMini">--</div></div>
        <div class="card"><div class="label">硬拦截</div><div class="value" id="wmPassCard">--</div><div class="mini" id="wmPassMini">--</div></div>
        <div class="card"><div class="label">Reflection 轮次</div><div class="value" id="reflectionCard">--</div><div class="mini" id="reflectionMini">--</div></div>
      </div>
      <div class="process-grid">
        <div>
          <h2>物理校验记录</h2>
          <div class="process-hint">展示世界模型校验中风险最高的候选，重点看 Score、AvgRisk 和 RouteRisk。</div>
          <div class="wm-list" id="wmEvents"></div>
        </div>
        <div>
          <h2>候选 Reward Code</h2>
          <select id="candidateSelect"></select>
          <div class="code-meta" id="rewardCodeMeta">选择一个候选奖励后显示代码摘要。</div>
          <pre class="codebox" id="rewardCodeBox">暂无候选奖励代码</pre>
        </div>
        <div>
          <h2>Reflection 反馈</h2>
          <div class="table-hint" id="reflectionHint"></div>
          <div class="table-scroll">
            <table id="reflectionTable"></table>
          </div>
        </div>
      </div>
    </section>
  </main>
  {data_tag}
  <script>
    const ROOT_DATA = window.DASHBOARD_DATA;
    let DATA = ROOT_DATA;
    const COLORS = {{
      "Ours": "#2563eb",
      "Vanilla-Eureka": "#dc2626",
      "Ablation-WM": "#f59e0b",
      "Manual-R": "#059669"
    }};
    const METHODS = Object.keys(COLORS);
    const EXPERIMENT_SETS = (Array.isArray(ROOT_DATA.experiment_sets) && ROOT_DATA.experiment_sets.length)
      ? ROOT_DATA.experiment_sets
      : [{{ label: "当前实验", payload: ROOT_DATA }}];
    let activeExperimentSetIndex = 0;
    let DEPLOYMENT_REPLAYS = [];
    let SIM_DT = 0.1;
    let WAREHOUSES = [];
    let activeReplayIndex = 0;
    let activeWarehouse = "default_warehouse";
    function replayWarehouseKey(replay) {{
      const map = replay && replay.warehouse_map ? replay.warehouse_map : {{}};
      return map.name || map.source || "default_warehouse";
    }}
    function replayWarehouseLabel(replayOrKey) {{
      const key = typeof replayOrKey === "string" ? replayOrKey : replayWarehouseKey(replayOrKey);
      const labels = {{
        "flow_warehouse": "通道型基准仓库",
        "production_warehouse": "收发货分区仓库",
        "dense_warehouse": "高密度压力仓库",
        "default_warehouse": "默认仓库"
      }};
      return labels[key] || key;
    }}
    function refreshDerivedData(resetReplay = true) {{
      DEPLOYMENT_REPLAYS = (Array.isArray(DATA.deployment_replays) && DATA.deployment_replays.length)
        ? DATA.deployment_replays
        : ((DATA.deployment_replay && DATA.deployment_replay.points) ? [DATA.deployment_replay] : []);
      SIM_DT = Number((DEPLOYMENT_REPLAYS[0] || DATA.deployment_replay || {{}}).sim_dt || DATA.config.sim_dt || DATA.config.dt || 0.1);
      WAREHOUSES = [];
      DEPLOYMENT_REPLAYS.forEach(replay => {{
        const key = replayWarehouseKey(replay);
        if (!WAREHOUSES.some(item => item.key === key)) {{
          WAREHOUSES.push({{ key, label: replayWarehouseLabel(key) }});
        }}
      }});
      if (resetReplay) {{
        activeReplayIndex = 0;
        activeWarehouse = DEPLOYMENT_REPLAYS.length ? replayWarehouseKey(DEPLOYMENT_REPLAYS[0]) : "default_warehouse";
      }}
    }}
    refreshDerivedData(true);
    let replayFrame = 0;
    let replayPlaying = false;
    let replayTimer = null;
    let dispatchExecuted = false;
    let dispatchGenerating = false;
    let dispatchTimer = null;
    const DISPATCH_DELAY_MS = 650;
    const TASK_INPUT_EXAMPLES = [
      {{
        warehouse: "production_warehouse",
        label: "生产仓质检出库",
        text: "生产仓质检出库任务：R0读取拣货单，R2到B2横向货架取下重载箱，R1在PACK准备交接；完成交接后前往QC复核，最后送至右下出库缓存区。"
      }},
      {{
        warehouse: "production_warehouse",
        label: "入库补货闭环",
        text: "生产仓入库补货闭环：R2从入库缓存接收补货箱，R0扫描B1空位，R1在PACK准备交接；随后到C2补货、C1复核、QC确认后回PACK提交。"
      }},
      {{
        warehouse: "production_warehouse",
        label: "五车分拣波次",
        text: "生产仓新增五机器人分拣出库波次：R0复核SKU，R1负责PACK交接位，R2到B2取重载箱，R3扫描C2高位标签，R4负责QC质检与队列护航；五车完成取货、扫描、交接、质检和出库提交。"
      }},
      {{
        warehouse: "production_warehouse",
        label: "五车补货盘点",
        text: "生产仓新增五机器人入库补货与盘点复核任务：R2接收重载补货箱，R0扫描B1空位，R3扫描C1高位标签，R1建立PACK交接位，R4负责QC质检护航；五车完成补货、复核、质检和提交。"
      }},
    ];

    function pct(v) {{ return `${{(v * 100).toFixed(1)}}%`; }}
    function avg(values) {{ return values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0; }}
    function truthy(v) {{ return v === true || String(v).toLowerCase() === "true"; }}
    function fmt(v) {{ return typeof v === "number" ? v.toFixed(3) : (v ?? ""); }}
    function esc(value) {{
      const span = document.createElement("span");
      span.textContent = value ?? "";
      return span.innerHTML;
    }}
    function compactText(value, max = 120) {{
      const text = String(value ?? "").replace(/\s+/g, " ").trim();
      return text.length > max ? `${{text.slice(0, max - 1)}}…` : text;
    }}
    function setText(id, text) {{
      const node = document.getElementById(id);
      if (node) node.textContent = text;
    }}
    function nicePercentMax(values, floor = 2) {{
      const raw = Math.max(...values.map(v => Number(v || 0)), 0);
      const padded = Math.max(raw * 1.25, floor);
      if (padded <= 1) return 1;
      if (padded <= 2) return 2;
      if (padded <= 5) return 5;
      if (padded <= 10) return 10;
      if (padded <= 25) return 25;
      if (padded <= 50) return 50;
      return 100;
    }}
    function parseWmMetrics(row) {{
      const msg = String(row.wm_msg || "");
      const score = Number((msg.match(/Score:\\s*([0-9.]+)/) || [])[1] || 1);
      const hard = Number((msg.match(/HardViolations:\\s*([0-9.]+)/) || [])[1] || 0);
      const soft = Number((msg.match(/SoftRisk:\\s*([0-9.]+)/) || [])[1] || 0);
      let avgRisk = Number((msg.match(/AvgRisk:\\s*([0-9.]+)/) || [])[1] || NaN);
      const routeRisk = Number((msg.match(/RouteRisk:\\s*([0-9.]+)/) || [])[1] || 0);
      const horizon = Number((msg.match(/H=([0-9]+)/) || [])[1] || 15);
      if (!Number.isFinite(avgRisk)) avgRisk = soft / Math.max(1, horizon * 3);
      const rejected = row.wm_msg && row.wm_msg !== "Skipped" && !truthy(row.wm_safe);
      const warned = msg.includes("Decision: PASS-WARN");
      const alert = rejected || warned || hard > 0 || routeRisk >= 0.45 || avgRisk >= 0.24 || score < 0.9;
      return {{ score, hard, soft, avgRisk, routeRisk, rejected, alert }};
    }}
    function wmVerdict(row) {{
      if (!row.wm_msg || row.wm_msg === "Skipped") return {{ text: "跳过", cls: "" }};
      const metrics = parseWmMetrics(row);
      if (metrics.rejected) return {{ text: "拦截", cls: "warn" }};
      if (metrics.alert) return {{ text: "风险", cls: "warn" }};
      return {{ text: "通过", cls: "ok" }};
    }}
    function formatCell(column, value) {{
      if (typeof value !== "number") return value ?? "";
      if (column === "completion_score" || column === "violation_rate") return pct(value);
      if (column === "eureka_score") return value.toFixed(3);
      return Number.isInteger(value) ? value.toFixed(0) : value.toFixed(3);
    }}

    function methodRows(method) {{ return DATA.summary.filter(r => r.method === method); }}
    function methodCandidates(method) {{ return DATA.reward_search.filter(r => r.method === method); }}
    function selectedRewardTask() {{
      const select = document.getElementById("rewardTaskSelect");
      return select ? String(select.value || "all") : "all";
    }}
    function rewardRowsForView(method) {{
      const task = selectedRewardTask();
      const rows = methodCandidates(method);
      return task === "all" ? rows : rows.filter(row => String(row.task_id ?? "") === task);
    }}
    function successRate(method) {{ const rows = methodRows(method); return avg(rows.map(r => truthy(r.success) ? 1 : 0)); }}
    function violationRate(method) {{ return avg(methodRows(method).map(r => Number(r.violation_rate || 0))); }}
    function completion(method) {{ return avg(methodRows(method).map(r => Number(r.completion_score || 0))); }}
    function taskCoverage(method) {{
      const rows = methodRows(method);
      const taskCount = Math.max((DATA.config.tasks || []).length, 1);
      return Math.min(1, rows.length / taskCount);
    }}
    function missionCompletion(method) {{
      const rows = methodRows(method);
      if (!rows.length) return 0;
      return completion(method);
    }}
    function coverageAdjustedCompletion(method) {{
      const rows = methodRows(method);
      if (!rows.length) return 0;
      return completion(method) * taskCoverage(method);
    }}

    function setupExperimentSelect() {{
      const select = document.getElementById("experimentSelect");
      if (!select) return;
      select.innerHTML = "";
      EXPERIMENT_SETS.forEach((set, index) => {{
        const payload = set.payload || {{}};
        const option = document.createElement("option");
        option.value = String(index);
        const tasks = payload.config && Array.isArray(payload.config.tasks) ? payload.config.tasks.length : 0;
        const rewards = Array.isArray(payload.reward_search) ? payload.reward_search.length : 0;
        option.textContent = `${{set.label || ("实验 " + (index + 1))}} · ${{rewards}}候选`;
        option.title = `${{tasks}} 个 DAG 节点，${{rewards}} 条奖励搜索记录`;
        select.appendChild(option);
      }});
      try {{
        const stored = window.localStorage ? window.localStorage.getItem("mrs_selected_scenario_id") : "";
        if (stored) {{
          const matched = EXPERIMENT_SETS.findIndex(set => String(set.scenario_id || (set.payload && set.payload.config && set.payload.config.scenario_id) || "") === stored);
          if (matched >= 0) {{
            activeExperimentSetIndex = matched;
            DATA = (EXPERIMENT_SETS[matched] || {{}}).payload || ROOT_DATA;
            refreshDerivedData(true);
          }}
        }}
      }} catch (err) {{}}
      select.value = String(activeExperimentSetIndex);
      select.disabled = EXPERIMENT_SETS.length <= 1;
      const initialNote = document.getElementById("experimentNote");
      if (initialNote) {{
        const current = EXPERIMENT_SETS[activeExperimentSetIndex] || EXPERIMENT_SETS[0] || {{}};
        const rows = Array.isArray(DATA.summary) ? DATA.summary.length : 0;
        const rewards = Array.isArray(DATA.reward_search) ? DATA.reward_search.length : 0;
        initialNote.textContent = `当前实验：${{current.label || "实验数据"}}，${{rows}} 条汇总，${{rewards}} 条奖励候选。`;
      }}
      select.addEventListener("change", () => {{
        activeExperimentSetIndex = Number(select.value || 0);
        const next = EXPERIMENT_SETS[activeExperimentSetIndex] || EXPERIMENT_SETS[0];
        DATA = next.payload || ROOT_DATA;
        refreshDerivedData(true);
        stopReplay();
        replayFrame = 0;
        dispatchExecuted = false;
        dispatchGenerating = false;
        if (dispatchTimer) clearTimeout(dispatchTimer);
        const note = document.getElementById("experimentNote");
        if (note) {{
          const rows = Array.isArray(DATA.summary) ? DATA.summary.length : 0;
          const rewards = Array.isArray(DATA.reward_search) ? DATA.reward_search.length : 0;
          note.textContent = `当前实验已切换：${{next.label || "实验数据"}}，${{rows}} 条汇总，${{rewards}} 条奖励候选。`;
        }}
        const warehouseSelect = document.getElementById("warehouseSelect");
        if (warehouseSelect) {{
          warehouseSelect.innerHTML = "";
          WAREHOUSES.forEach(item => {{
            const option = document.createElement("option");
            option.value = item.key;
            option.textContent = item.label;
            warehouseSelect.appendChild(option);
          }});
          warehouseSelect.value = activeWarehouse;
        }}
        renderPresetTasks();
        renderAll();
      }});
    }}

    function setupSelect() {{
      const select = document.getElementById("methodSelect");
      select.innerHTML = "";
      METHODS.forEach(m => {{
        const option = document.createElement("option");
        option.value = m;
        option.textContent = m;
        select.appendChild(option);
      }});
      select.value = "Ours";
      select.addEventListener("change", () => {{
        stopReplay();
        replayFrame = 0;
        renderAll();
      }});
    }}

    function setupCandidateSelect() {{
      const select = document.getElementById("candidateSelect");
      select.addEventListener("change", () => renderRewardCode(select.value));
      const taskSelect = document.getElementById("rewardTaskSelect");
      if (taskSelect) {{
        taskSelect.addEventListener("change", () => {{
          const method = document.getElementById("methodSelect").value;
          renderRewardSearchTable(method);
          renderCandidateOptions(method);
        }});
      }}
    }}

    function setupReplayControls() {{
      const button = document.getElementById("replayPlayBtn");
      const slider = document.getElementById("replaySlider");
      button.addEventListener("click", toggleReplay);
      slider.addEventListener("input", () => {{
        replayFrame = Number(slider.value || 0);
        drawReplay();
      }});
    }}

    function replayIndicesForWarehouse(key = activeWarehouse) {{
      const indices = [];
      DEPLOYMENT_REPLAYS.forEach((replay, index) => {{
        if (replayWarehouseKey(replay) === key) indices.push(index);
      }});
      return indices.length ? indices : DEPLOYMENT_REPLAYS.map((_, index) => index);
    }}

    function currentWarehouseReplays() {{
      return replayIndicesForWarehouse(activeWarehouse).map(index => ({{ replay: DEPLOYMENT_REPLAYS[index], index }}));
    }}

    function syncWarehouseHint() {{
      const hint = document.getElementById("warehouseHint");
      if (!hint) return;
      const count = replayIndicesForWarehouse(activeWarehouse).length;
      hint.textContent = `${{replayWarehouseLabel(activeWarehouse)}} · 已绑定 ${{count}} 条部署 replay / checkpoint 轨迹`;
    }}

    function setupWarehouseSelect() {{
      const select = document.getElementById("warehouseSelect");
      if (!select) return;
      select.innerHTML = "";
      const list = WAREHOUSES.length ? WAREHOUSES : [{{ key: activeWarehouse, label: replayWarehouseLabel(activeWarehouse) }}];
      list.forEach(item => {{
        const option = document.createElement("option");
        option.value = item.key;
        option.textContent = item.label;
        select.appendChild(option);
      }});
      select.value = activeWarehouse;
      select.addEventListener("change", () => {{
        activeWarehouse = select.value;
        dispatchExecuted = false;
        dispatchGenerating = false;
        if (dispatchTimer) clearTimeout(dispatchTimer);
        const index = replayIndicesForWarehouse(activeWarehouse)[0] || 0;
        selectReplay(index, true, false);
        const hint = document.getElementById("dispatchHint");
        if (hint) hint.textContent = "已切换仓库模型，点击“执行分配”后使用该仓库对应 checkpoint 生成部署动图。";
      }});
      syncWarehouseHint();
    }}

    function setupTaskInteraction() {{
      const executeButton = document.getElementById("executeTaskBtn");
      const taskInput = document.getElementById("taskInput");
      executeButton.addEventListener("click", executeAllocation);
      setupWarehouseSelect();
      if (taskInput) {{
        taskInput.addEventListener("input", () => {{
          dispatchExecuted = false;
          dispatchGenerating = false;
          if (dispatchTimer) clearTimeout(dispatchTimer);
          renderMissionBanner(deploymentReplay());
          renderGenerationProcess(deploymentReplay());
          renderDeploymentMetrics(deploymentReplay());
          renderAssignmentTable(deploymentReplay());
          drawReplay();
        }});
      }}
      renderTaskExamples();
      renderPresetTasks();
    }}

    function drawBars(id, title, values, maxValue, suffix = "") {{
      const canvas = document.getElementById(id);
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#1f2937";
      ctx.font = "600 15px Arial";
      ctx.fillText(title, 16, 24);
      const left = 54, top = 42, width = canvas.width - 86, height = canvas.height - 78;
      const gap = 18;
      const barW = (width - gap * (METHODS.length - 1)) / METHODS.length;
      ctx.strokeStyle = "#e5e7eb";
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {{
        const y = top + height - height * i / 4;
        const tick = maxValue * i / 4;
        ctx.beginPath();
        ctx.moveTo(left, y);
        ctx.lineTo(left + width, y);
        ctx.stroke();
        ctx.fillStyle = "#667085";
        ctx.font = "11px Arial";
        ctx.textAlign = "right";
        ctx.fillText(`${{tick.toFixed(tick < 10 ? 1 : 0)}}${{suffix}}`, left - 7, y + 4);
      }}
      ctx.textAlign = "left";
      METHODS.forEach((method, i) => {{
        const value = Number(values[method] || 0);
        const h = Math.max(0, Math.min(1, value / Math.max(maxValue, 1e-6))) * height;
        const x = left + i * (barW + gap);
        const y = top + height - h;
        ctx.fillStyle = COLORS[method];
        ctx.fillRect(x, y, barW, h);
        ctx.fillStyle = "#1f2937";
        ctx.font = "12px Arial";
        ctx.textAlign = "center";
        ctx.fillText(`${{value.toFixed(value < 10 ? 1 : 0)}}${{suffix}}`, x + barW / 2, Math.max(top + 12, y - 6));
        ctx.fillStyle = "#667085";
        ctx.fillText(method, x + barW / 2, top + height + 22);
      }});
      ctx.textAlign = "left";
    }}

    function smoothValues(values, windowSize) {{
      return values.map((_, i) => {{
        const start = Math.max(0, i - windowSize + 1);
        const slice = values.slice(start, i + 1);
        return avg(slice);
      }});
    }}

    function drawLine(id, title, rows, field, percentMode = false) {{
      const canvas = document.getElementById(id);
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = "#1f2937";
      ctx.font = "600 15px Arial";
      ctx.fillText(title, 16, 24);
      const left = 58, top = 42, width = canvas.width - 86, height = canvas.height - 78;
      const vals = rows.map(r => Number(r[field] || 0) * (percentMode ? 100 : 1));
      if (!vals.length) {{
        ctx.fillStyle = "#667085";
        ctx.font = "12px Arial";
        ctx.fillText("No training history available.", left, top + 24);
        return;
      }}
      let minV = Math.min(...vals), maxV = Math.max(...vals);
      if (percentMode) {{
        minV = Math.max(0, Math.floor((minV - 2) / 5) * 5);
        maxV = Math.min(100, Math.ceil((maxV + 2) / 5) * 5);
      }} else {{
        const pad = Math.max((maxV - minV) * 0.12, 0.2);
        minV -= pad;
        maxV += pad;
      }}
      if (Math.abs(maxV - minV) < 1e-6) {{
        minV -= 1;
        maxV += 1;
      }}
      ctx.strokeStyle = "#e5e7eb";
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {{
        const y = top + height - height * i / 4;
        const tick = minV + (maxV - minV) * i / 4;
        ctx.beginPath();
        ctx.moveTo(left, y);
        ctx.lineTo(left + width, y);
        ctx.stroke();
        ctx.fillStyle = "#667085";
        ctx.font = "11px Arial";
        ctx.textAlign = "right";
        ctx.fillText(`${{tick.toFixed(percentMode ? 0 : 2)}}${{percentMode ? "%" : ""}}`, left - 7, y + 4);
      }}

      const xAt = i => left + width * (i / Math.max(vals.length - 1, 1));
      const yAt = v => top + height - ((v - minV) / Math.max(maxV - minV, 1e-6)) * height;
      ctx.save();
      ctx.strokeStyle = "#cbd5e1";
      ctx.setLineDash([4, 4]);
      for (let i = 1; i < rows.length; i++) {{
        if (rows[i].task_id !== rows[i - 1].task_id) {{
          const x = xAt(i);
          ctx.beginPath();
          ctx.moveTo(x, top);
          ctx.lineTo(x, top + height);
          ctx.stroke();
        }}
      }}
      ctx.restore();

      const color = COLORS[rows[0].method] || "#2563eb";
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.22;
      ctx.lineWidth = 1;
      ctx.beginPath();
      vals.forEach((v, i) => {{
        const x = xAt(i), y = yAt(v);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }});
      ctx.stroke();
      ctx.globalAlpha = 1;

      const windowSize = Math.max(3, Math.min(25, Math.floor(vals.length / 40) || 3));
      const smooth = smoothValues(vals, windowSize);
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      smooth.forEach((v, i) => {{
        const x = xAt(i), y = yAt(v);
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }});
      ctx.stroke();

      const last = vals[vals.length - 1];
      ctx.fillStyle = "#667085";
      ctx.font = "11px Arial";
      ctx.textAlign = "left";
      ctx.fillText(`steps ${{rows.length}} · final ${{last.toFixed(percentMode ? 1 : 2)}}${{percentMode ? "%" : ""}} · smooth window ${{windowSize}}`, left, top + height + 22);
    }}

    function drawMap(method) {{
      const canvas = document.getElementById("mapCanvas");
      const ctx = canvas.getContext("2d");
      const W = canvas.width, H = canvas.height;
      const pad = 44;
      const side = Math.min(W - 2 * pad, H - 122);
      const ox = pad, oy = 56;
      const scale = side / 20;
      const toX = x => ox + x * scale;
      const toY = y => oy + (20 - y) * scale;
      const agentColors = ["#2563eb", "#f59e0b", "#059669", "#7c3aed", "#0891b2"];

      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = "#1f2937";
      ctx.font = "600 15px Arial";
      ctx.fillText(`最终任务快照 · ${{method}}`, ox, 26);
      ctx.fillStyle = "#667085";
      ctx.font = "12px Arial";
      ctx.fillText("线段表示最后一个子任务的起点到终点，右侧条形表示每个机器人距离目标点的剩余距离。", ox, 44);

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(ox, oy, side, side);
      ctx.strokeStyle = "#d9dee7";
      ctx.lineWidth = 1;
      ctx.strokeRect(ox, oy, side, side);
      for (let i = 1; i < 20; i++) {{
        ctx.globalAlpha = i % 5 === 0 ? 0.35 : 0.14;
        ctx.beginPath();
        ctx.moveTo(toX(i), oy);
        ctx.lineTo(toX(i), oy + side);
        ctx.moveTo(ox, toY(i));
        ctx.lineTo(ox + side, toY(i));
        ctx.stroke();
      }}
      ctx.globalAlpha = 1;

      const replay = currentReplay(method);
      const maxFrameForTask = replay ? Math.max(0, replay.points.length - 1) : 0;
      replayFrame = Math.max(0, Math.min(replayFrame, maxFrameForTask));
      const activeTask = replay ? taskForFrame(replay, replayFrame) : null;
      const activeShelves = shelfNamesForTask(activeTask);

      const shelves = (replay && replay.warehouse_obstacles) || DATA.config.warehouse_obstacles || [
        {{name: "S1", x1: 6.0, y1: 2.0, x2: 7.2, y2: 8.4}},
        {{name: "S2", x1: 9.3, y1: 2.0, x2: 10.7, y2: 7.5}},
        {{name: "S3", x1: 12.8, y1: 2.0, x2: 14.0, y2: 8.4}},
        {{name: "S4", x1: 6.0, y1: 11.6, x2: 7.2, y2: 18.0}},
        {{name: "S5", x1: 9.3, y1: 12.5, x2: 10.7, y2: 18.0}},
        {{name: "S6", x1: 12.8, y1: 11.6, x2: 14.0, y2: 18.0}},
        {{name: "PACK", x1: 9.0, y1: 9.0, x2: 11.0, y2: 11.0}},
      ];
      shelves.forEach((shelf, index) => {{
        const x = toX(shelf.x1);
        const y = toY(shelf.y2);
        const w = (shelf.x2 - shelf.x1) * scale;
        const h = (shelf.y2 - shelf.y1) * scale;
        ctx.fillStyle = shelf.name === "PACK" ? "rgba(214,39,40,.16)" : "rgba(80,80,80,.18)";
        ctx.fillRect(x, y, w, h);
        ctx.strokeStyle = shelf.name === "PACK" ? "#b42318" : "#475467";
        ctx.lineWidth = 1;
        ctx.strokeRect(x, y, w, h);
        if (index % 2 === 0 || shelf.name === "PACK") {{
          ctx.fillStyle = "#1f2937";
          ctx.font = "10px Arial";
          ctx.fillText(shelf.name || "S", x + 3, y + 12);
        }}
      }});

      const targetColors = ["#9467bd", "#8c564b", "#17becf", "#bcbd22", "#e377c2"];
      (DATA.config.tasks || []).forEach((task, i) => {{
        ctx.fillStyle = targetColors[i % targetColors.length];
        star(ctx, toX(task.target[0]), toY(task.target[1]), 7, 14, 5);
        ctx.fillStyle = "#1f2937";
        ctx.font = "12px Arial";
        ctx.fillText(`T${{task.id}}`, toX(task.target[0]) + 10, toY(task.target[1]) - 8);
      }});

      const rows = DATA.trajectories.filter(t => t.method === method && t.points && t.points.length);
      const active = rows.length ? rows[rows.length - 1] : null;
      if (!active) {{
        ctx.fillStyle = "#667085";
        ctx.font = "13px Arial";
        ctx.fillText("No trajectory data available.", ox + 16, oy + 24);
        return;
      }}

      const target = active.target || [15, 15];
      const startStep = active.points[0];
      const endStep = active.points[active.points.length - 1];
      const agents = endStep.length;
      let maxDist = 1;
      const distances = [];
      for (let a = 0; a < agents; a++) {{
        const end = endStep[a];
        const dist = Math.hypot(end[0] - target[0], end[1] - target[1]);
        distances.push(dist);
        maxDist = Math.max(maxDist, dist);
      }}

      for (let a = 0; a < agents; a++) {{
        const start = startStep[a];
        const end = endStep[a];
        const color = agentColors[a % agentColors.length];
        const sx = toX(start[0]), sy = toY(start[1]);
        const ex = toX(end[0]), ey = toY(end[1]);
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.moveTo(sx, sy);
        ctx.lineTo(ex, ey);
        ctx.stroke();
        drawArrowHead(ctx, sx, sy, ex, ey, color);
        ctx.globalAlpha = 0.28;
        ctx.beginPath();
        ctx.arc(sx, sy, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.globalAlpha = 1;
        ctx.beginPath();
        ctx.arc(ex, ey, 7, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = "#111827";
        ctx.font = "12px Arial";
        ctx.fillText(`R${{a}}`, ex + 8, ey + 4);
      }}

      const panelX = ox + side + 28;
      const panelY = oy + 18;
      ctx.fillStyle = "#1f2937";
      ctx.font = "14px Arial";
      ctx.fillText(`当前目标: Task ${{active.task_id}} (${{target[0]}}, ${{target[1]}})`, panelX, panelY);
      ctx.font = "12px Arial";
      ctx.fillStyle = "#667085";
      ctx.fillText("剩余距离", panelX, panelY + 24);
      for (let a = 0; a < agents; a++) {{
        const y = panelY + 52 + a * 34;
        const width = 180;
        ctx.fillStyle = "#eef2f7";
        ctx.fillRect(panelX, y, width, 10);
        ctx.fillStyle = agentColors[a % agentColors.length];
        ctx.fillRect(panelX, y, width * Math.min(1, distances[a] / maxDist), 10);
        ctx.fillStyle = "#1f2937";
        ctx.font = "12px Arial";
        ctx.fillText(`R${{a}}  ${{distances[a].toFixed(2)}} m`, panelX, y - 5);
      }}
    }}

    function drawArrowHead(ctx, sx, sy, ex, ey, color) {{
      const angle = Math.atan2(ey - sy, ex - sx);
      const size = 9;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.moveTo(ex, ey);
      ctx.lineTo(ex - size * Math.cos(angle - Math.PI / 6), ey - size * Math.sin(angle - Math.PI / 6));
      ctx.lineTo(ex - size * Math.cos(angle + Math.PI / 6), ey - size * Math.sin(angle + Math.PI / 6));
      ctx.closePath();
      ctx.fill();
    }}

    function star(ctx, x, y, inner, outer, points) {{
      ctx.beginPath();
      for (let i = 0; i < points * 2; i++) {{
        const r = i % 2 ? inner : outer;
        const a = Math.PI / points * i - Math.PI / 2;
        const px = x + Math.cos(a) * r;
        const py = y + Math.sin(a) * r;
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }}
      ctx.closePath();
      ctx.fill();
    }}

    function shelfNamesForTask(task) {{
      return new Set(String(task && task.shelf ? task.shelf : "")
        .split(",")
        .map(item => item.trim())
        .filter(Boolean));
    }}

    function interactionLabel(task) {{
      const type = String(task && task.interaction ? task.interaction : "").toLowerCase();
      if (type === "pick") return "取货";
      if (type === "scan") return "扫描";
      if (type === "transfer") return "交接";
      if (type === "deliver") return "提交";
      if (type === "prepare") return "到位";
      return "执行";
    }}

    function agentTargetForTask(task, index) {{
      const targets = task && task.agent_targets;
      if (Array.isArray(targets) && targets[index]) return targets[index];
      if (targets && targets[String(index)]) return targets[String(index)];
      return task && task.target ? task.target : null;
    }}

    function replayRowsForMethod(method) {{
      return DATA.trajectories
        .filter(t => t.method === method && Array.isArray(t.points) && t.points.length)
        .sort((a, b) => Number(a.task_id || 0) - Number(b.task_id || 0));
    }}

    function coord(v) {{
      const n = Number(v);
      return Number.isFinite(n) ? n.toFixed(1) : "--";
    }}

    function deploymentReplay() {{
      const replay = DEPLOYMENT_REPLAYS[activeReplayIndex] || DATA.deployment_replay || {{}};
      if (!Array.isArray(replay.points) || !replay.points.length) return null;
      return {{
        source: "deployment",
        sourceLabel: "部署推理轨迹",
        method: replay.method || "Ours",
        scenario_id: replay.scenario_id || `scenario_${{activeReplayIndex + 1}}`,
        scenario_name: replay.scenario_name || `任务 ${{activeReplayIndex + 1}}`,
        instruction: replay.instruction || "",
        agent_profiles: replay.agent_profiles || [],
        points: replay.points,
        tasks: replay.tasks || DATA.config.tasks || [],
        task_frames: replay.task_frames || [],
        response_time_ms: Number(replay.response_time_ms || 0),
        execution_time_s: Number(replay.execution_time_s || 0),
        deadline_s: Number(replay.deadline_s || 0),
        deadline_margin_s: Number(replay.deadline_margin_s || 0),
        loaded_policy_count: Number(replay.loaded_policy_count || 0),
        min_obstacle_clearance: Number(replay.min_obstacle_clearance || 0),
        min_wall_clearance: Number(replay.min_wall_clearance || 0),
        trajectory_mode: replay.trajectory_mode || "",
        checkpoint_mode: replay.checkpoint_mode || "",
        model: replay.model || null,
        warehouse_obstacles: replay.warehouse_obstacles || DATA.config.warehouse_obstacles || [],
        total_steps: Number(replay.total_steps || replay.points.length - 1),
      }};
    }}

    function stitchedTrainingReplay(method) {{
      const rows = replayRowsForMethod(method);
      if (!rows.length) return null;
      const points = [];
      const frames = [];
      rows.forEach(row => {{
        const startFrame = Math.max(0, points.length - 1);
        row.points.forEach((point, index) => {{
          if (points.length && index === 0) return;
          points.push(point);
        }});
        frames.push({{
          task_id: row.task_id,
          desc: row.desc || `Task ${{row.task_id}}`,
          target: row.target || [15, 15],
          start_frame: startFrame,
          end_frame: Math.max(0, points.length - 1),
          success: true,
        }});
      }});
      return {{
        source: "training",
        sourceLabel: "训练轨迹拼接",
        method,
        points,
        tasks: DATA.config.tasks || [],
        task_frames: frames,
        response_time_ms: 0,
        total_steps: points.length - 1,
      }};
    }}

    function currentReplay(method) {{
      return deploymentReplay() || stitchedTrainingReplay(method);
    }}

    function assignedProfileForTask(task, index, profiles) {{
      const list = profiles && profiles.length ? profiles : [
        {{code: "R0", name: "轻载高速机器人", role: "高速巡检 / 小件转运", mass: 1, max_v: 5, load_limit: 5}},
        {{code: "R1", name: "中载协同机器人", role: "通用搬运 / 协同避障", mass: 3, max_v: 3, load_limit: 12}},
        {{code: "R2", name: "重载稳定机器人", role: "重载补货 / 稳定通行", mass: 5, max_v: 2, load_limit: 20}},
      ];
      const text = `${{task.desc || ""}} ${{task.type || ""}}`.toLowerCase();
      if (/补货|重载|容器|货物/.test(text)) return list[2] || list[list.length - 1];
      if (/扫描|巡检|检查|标签|盘点/.test(text)) return list[0] || list[0];
      if (/提交|复核|协同/.test(text)) return list[1] || list[0];
      return list[index % list.length];
    }}

    function requiredRobotText(task, profiles) {{
      const list = profiles && profiles.length ? profiles : [];
      const ids = Array.isArray(task.required_agents) && task.required_agents.length
        ? task.required_agents.map(v => Number(v))
        : [Number(assignedProfileForTask(task, 0, profiles).id || 0)];
      return ids.map(id => {{
        const profile = list.find(item => Number(item.id) === id) || list[id] || {{code: `R${{id}}`, name: "异构机器人"}};
        return `${{profile.code || ("R" + id)}}`;
      }}).join(" + ");
    }}

    function assignmentReason(task, profile) {{
      const desc = String(task.desc || "");
      const required = Array.isArray(task.required_agents) ? task.required_agents.length : 0;
      if (required >= 3) return "识别 + 协调 + 重载搬运";
      if (String(task.interaction || "").match(/pick/)) return "重载取货";
      if (String(task.interaction || "").match(/scan/)) return "视觉/条码识别";
      if (String(task.interaction || "").match(/transfer|deliver/)) return "交接与协同配送";
      if (desc.match(/补货|重载|容器|货物/)) return "载荷优先";
      if (desc.match(/扫描|巡检|检查|标签|盘点/)) return "速度优先";
      if (desc.match(/提交|复核/)) return "稳定协同";
      return profile && Number(profile.max_v) >= 4 ? "快速导航" : "队列均衡";
    }}

    function secondsText(value) {{
      const n = Number(value);
      return Number.isFinite(n) && n > 0 ? `${{n.toFixed(1)}}s` : "待生成";
    }}

    function renderMissionBanner(replay) {{
      const root = document.getElementById("missionBanner");
      if (!root) return;
      const taskInput = document.getElementById("taskInput");
      const typed = taskInput ? String(taskInput.value || "").trim() : "";
      const current = replay || deploymentReplay() || {{}};
      const title = typed && (!current.instruction || typed !== current.instruction)
        ? "现场输入任务"
        : (current.scenario_name || "待发布总任务");
      const desc = typed || current.instruction || "选择备用任务或输入任务后，点击执行分配生成子任务 DAG。";
      const tasks = Array.isArray(current.tasks) ? current.tasks.length : 0;
      const required = new Set();
      (current.tasks || []).forEach(task => (task.required_agents || []).forEach(id => required.add(Number(id))));
      const meta = [];
      if (dispatchExecuted) {{
        meta.push(replayWarehouseLabel(replayWarehouseKey(current)));
        if (tasks) meta.push(`${{tasks}}个DAG节点`);
        if (required.size) meta.push(`${{required.size}}类机器人参与`);
        if (Number(current.deadline_s) > 0) meta.push(`定义时限 ${{secondsText(current.deadline_s)}}`);
      }}
      root.innerHTML = `
        <div class="eyebrow">总任务</div>
        <div class="title">${{esc(title)}}</div>
        <div class="desc">${{esc(compactText(desc, 210))}}</div>
        ${{meta.length ? `<div class="mission-meta">${{meta.map(item => `<span>${{esc(item)}}</span>`).join("")}}</div>` : ""}}
      `;
    }}

    function renderGenerationProcess(replay) {{
      const root = document.getElementById("generationSteps");
      if (!root) return;
      const tasks = replay && replay.tasks ? replay.tasks : [];
      const loaded = replay && Number(replay.loaded_policy_count) ? Number(replay.loaded_policy_count) : (replay && replay.task_frames ? replay.task_frames.filter(t => t.policy_loaded).length : 0);
      const sec = dispatchExecuted && replay && replay.response_time_ms ? `${{(Number(replay.response_time_ms) / 1000).toFixed(2)}}s` : (dispatchGenerating ? "生成中" : "待执行");
      const status = dispatchExecuted ? "已生成" : (dispatchGenerating ? "生成中" : "待执行");
      const taskText = dispatchExecuted ? `${{tasks.length || 0}} 个任务节点` : (dispatchGenerating ? "解析中" : "待生成");
      const assignText = dispatchExecuted ? "按识别/协调/载荷能力分配" : (dispatchGenerating ? "匹配异构能力" : "待生成");
      const checkpointText = dispatchExecuted ? `${{loaded}}/${{tasks.length || 0}} checkpoint · ${{sec}}` : (dispatchGenerating ? "加载 checkpoint" : "待执行");
      const steps = [
        ["1", "任务输入", replay && replay.scenario_name ? replay.scenario_name : "待选择任务", status],
        ["2", "语义分解 DAG", taskText, status],
        ["3", "异构分配", assignText, status],
        ["4", "部署推理", checkpointText, dispatchExecuted ? "可播放" : (dispatchGenerating ? "生成中" : "待点击")],
      ];
      root.innerHTML = steps.map(row => `
        <div class="generation-step">
          <div class="dot">${{row[0]}}</div>
          <div><strong>${{esc(row[1])}}</strong><span>${{esc(row[2])}}</span></div>
          <span>${{esc(row[3])}}</span>
        </div>
      `).join("");
    }}

    function renderDeploymentMetrics(replay) {{
      const root = document.getElementById("deployMetrics");
      if (!root) return;
      if (!dispatchExecuted && !dispatchGenerating) {{
        root.innerHTML = "";
        return;
      }}
      if (dispatchGenerating) {{
        root.innerHTML = `<div class="deploy-metric"><div class="label">生成状态</div><div class="value">解析中</div></div><div class="deploy-metric"><div class="label">部署响应</div><div class="value">计算中</div></div>`;
        return;
      }}
      const tasks = replay && replay.tasks ? replay.tasks.length : 0;
      const frames = replay && replay.task_frames ? replay.task_frames : [];
      const loaded = replay && Number(replay.loaded_policy_count) ? Number(replay.loaded_policy_count) : frames.filter(t => t.policy_loaded).length;
      const success = frames.filter(t => t.success).length;
      const response = dispatchExecuted && replay && replay.response_time_ms ? `${{(Number(replay.response_time_ms) / 1000).toFixed(2)}}s` : "待生成";
      const execTime = dispatchExecuted && replay && replay.execution_time_s ? secondsText(replay.execution_time_s) : (dispatchExecuted && replay && replay.total_steps ? `${{(Number(replay.total_steps) * SIM_DT).toFixed(1)}}s` : "待生成");
      const deadline = dispatchExecuted && replay && replay.deadline_s ? secondsText(replay.deadline_s) : "待生成";
      const modelParams = replay && replay.model && Number(replay.model.total_params)
        ? Number(replay.model.total_params).toLocaleString("zh-CN")
        : "待生成";
      const clearance = dispatchExecuted && replay && Number(replay.min_obstacle_clearance)
        ? `${{Number(replay.min_obstacle_clearance).toFixed(2)}}m`
        : "待生成";
      const items = [
        ["仓库模型", replay ? replayWarehouseLabel(replayWarehouseKey(replay)) : "待选择"],
        ["DAG节点", `${{tasks}}`],
        ["策略加载", dispatchExecuted ? `${{loaded}}/${{tasks}}` : "待执行"],
        ["部署响应", response],
        ["定义时限", deadline],
        ["执行时长", execTime],
        ["执行成功", dispatchExecuted ? `${{success}}/${{tasks}}` : "待验证"],
        ["安全间距", clearance],
      ];
      root.innerHTML = items.map(item => `<div class="deploy-metric"><div class="label">${{esc(item[0])}}</div><div class="value">${{esc(item[1])}}</div></div>`).join("");
    }}

    function renderAssignmentTable(replay) {{
      const table = document.getElementById("assignmentTable");
      if (!table) return;
      const block = table.closest(".assignment-block");
      if (block) block.style.display = (dispatchExecuted || dispatchGenerating) ? "" : "none";
      if (!dispatchExecuted) {{
        table.innerHTML = dispatchGenerating ? `<tbody><tr><td>正在生成子任务分配...</td></tr></tbody>` : "";
        return;
      }}
      const tasks = replay && replay.tasks ? replay.tasks : [];
      const frames = replay && replay.task_frames ? replay.task_frames : [];
      const profiles = replay && replay.agent_profiles ? replay.agent_profiles : [];
      const columns = ["子任务", "交互点", "参与机器人", "分配依据", "策略状态"];
      table.innerHTML = `<thead><tr>${{columns.map(c => `<th>${{c}}</th>`).join("")}}</tr></thead>`;
      const body = document.createElement("tbody");
      tasks.forEach((task, index) => {{
        const frame = frames[index] || {{}};
        const profile = assignedProfileForTask(task, index, profiles);
        const target = task.target || ["?", "?"];
        const tr = document.createElement("tr");
        const values = [
          `T${{task.id}} · ${{task.desc || task.type || ""}}`,
          `(${{coord(target[0])}}, ${{coord(target[1])}})`,
          requiredRobotText(task, profiles),
          assignmentReason(task, profile),
          dispatchExecuted ? `${{frame.policy_loaded ? "checkpoint 已加载" : "规则接管"}} / ${{frame.success ? "完成" : "待验证"}}` : "待执行分配",
        ];
        values.forEach((value, colIndex) => {{
          const td = document.createElement("td");
          if (colIndex === 4) {{
            const badge = document.createElement("span");
            badge.className = `badge ${{String(value).includes("完成") ? "ok" : "warn"}}`;
            badge.textContent = value;
            td.appendChild(badge);
          }} else {{
            td.textContent = value;
          }}
          tr.appendChild(td);
        }});
        body.appendChild(tr);
      }});
      table.appendChild(body);
    }}

    function renderTaskExamples() {{
      const root = document.getElementById("taskExamples");
      const input = document.getElementById("taskInput");
      if (!root || !input) return;
      root.innerHTML = "";
      TASK_INPUT_EXAMPLES
        .filter(example => !example.warehouse || example.warehouse === activeWarehouse)
        .forEach(example => {{
          const button = document.createElement("button");
          button.type = "button";
          button.className = "example-button";
          button.textContent = example.label;
          button.title = example.text;
          button.addEventListener("click", () => {{
            input.value = example.text;
            dispatchExecuted = false;
            dispatchGenerating = false;
            if (dispatchTimer) clearTimeout(dispatchTimer);
            const hint = document.getElementById("dispatchHint");
            if (hint) hint.textContent = "已填入示例任务，点击“执行分配”后现场生成 DAG、分配表和部署动图。";
            renderMissionBanner(deploymentReplay());
            renderGenerationProcess(deploymentReplay());
            renderDeploymentMetrics(deploymentReplay());
            renderAssignmentTable(deploymentReplay());
            drawReplay();
          }});
          root.appendChild(button);
        }});
    }}

    function renderPresetTasks() {{
      const root = document.getElementById("presetTasks");
      if (!root) return;
      root.innerHTML = "";
      currentWarehouseReplays().forEach(({{ replay, index }}) => {{
        const button = document.createElement("button");
        button.type = "button";
        button.className = `preset-button${{index === activeReplayIndex ? " active" : ""}}`;
        const name = replay.scenario_name || `备用任务 ${{index + 1}}`;
        const count = Array.isArray(replay.tasks) ? replay.tasks.length : 0;
        const robots = new Set();
        (replay.tasks || []).forEach(task => (task.required_agents || []).forEach(id => robots.add(Number(id))));
        const robotText = robots.size ? `${{robots.size}}类机器人` : "异构协同";
        button.textContent = `${{name}} · ${{count}}节点 · ${{robotText}}`;
        button.addEventListener("click", () => {{
          dispatchExecuted = false;
        dispatchGenerating = false;
        if (dispatchTimer) clearTimeout(dispatchTimer);
        const taskInput = document.getElementById("taskInput");
        if (taskInput) taskInput.value = "";
        selectReplay(index, true, false);
        const hint = document.getElementById("dispatchHint");
        if (hint) hint.textContent = "已选择任务，点击“执行分配”后现场生成子任务 DAG、分配表和部署动图。";
      }});
        root.appendChild(button);
      }});
      renderTaskExamples();
      syncWarehouseHint();
    }}

    function scoreReplayByText(replay, text) {{
      const haystack = `${{replay.scenario_name || ""}} ${{replay.instruction || ""}} ${{(replay.tasks || []).map(t => t.desc || "").join(" ")}}`.toLowerCase();
      const normalized = String(text || "").toLowerCase().replace(/\s+/g, "");
      if (!normalized) return 0;
      let score = 0;
      for (const token of ["巡检", "盘点", "补货", "库存", "高位", "低位", "PACK", "QC", "容器", "标签", "复核", "出库", "质检", "取货", "交接", "分拣", "波次", "五机器人", "五车", "护航", "S3", "S5", "B2", "C2", "R3", "R4"]) {{
        if (String(text).includes(token) && haystack.includes(token.toLowerCase())) score += 4;
      }}
      for (const ch of normalized) {{
        if (haystack.includes(ch)) score += 0.08;
      }}
      return score;
    }}

    function bestReplayIndexForInput(text) {{
      if (!DEPLOYMENT_REPLAYS.length) return 0;
      if (!String(text || "").trim()) return activeReplayIndex;
      let best = activeReplayIndex;
      let bestScore = -Infinity;
      currentWarehouseReplays().forEach(({{ replay, index }}) => {{
        const score = scoreReplayByText(replay, text);
        if (score > bestScore) {{
          best = index;
          bestScore = score;
        }}
      }});
      return best;
    }}

    function selectReplay(index, fillInput = true, autoplay = false) {{
      if (!DEPLOYMENT_REPLAYS.length) return;
      activeReplayIndex = Math.max(0, Math.min(index, DEPLOYMENT_REPLAYS.length - 1));
      const replay = DEPLOYMENT_REPLAYS[activeReplayIndex];
      activeWarehouse = replayWarehouseKey(replay);
      const warehouseSelect = document.getElementById("warehouseSelect");
      if (warehouseSelect) warehouseSelect.value = activeWarehouse;
      const taskInput = document.getElementById("taskInput");
      if (fillInput && taskInput) taskInput.value = "";
      stopReplay();
      replayFrame = 0;
      renderPresetTasks();
      renderInstruction();
      renderDag();
      renderMissionBanner(deploymentReplay());
      renderGenerationProcess(deploymentReplay());
      renderDeploymentMetrics(deploymentReplay());
      renderAssignmentTable(deploymentReplay());
      populateReplayTasks(document.getElementById("methodSelect").value);
      renderAgentLegend(deploymentReplay());
      renderModelCard(deploymentReplay());
      syncWarehouseHint();
      drawReplay();
      if (autoplay) toggleReplay();
    }}

    function rememberScenario(replay) {{
      try {{
        if (window.localStorage && replay && replay.scenario_id) {{
          window.localStorage.setItem("mrs_selected_scenario_id", String(replay.scenario_id));
          window.localStorage.setItem("mrs_selected_scenario_name", String(replay.scenario_name || ""));
        }}
      }} catch (err) {{}}
    }}

    function executeAllocation() {{
      const input = document.getElementById("taskInput");
      const hint = document.getElementById("dispatchHint");
      const index = bestReplayIndexForInput(input ? input.value : "");
      const button = document.getElementById("executeTaskBtn");
      const finishButton = () => {{
        if (button) {{
          button.disabled = false;
          button.textContent = "执行分配";
        }}
      }};
      if (dispatchTimer) clearTimeout(dispatchTimer);
      dispatchExecuted = false;
      dispatchGenerating = true;
      activeReplayIndex = index;
      stopReplay();
      replayFrame = 0;
      renderPresetTasks();
      renderInstruction();
      renderDag();
      renderMissionBanner(deploymentReplay());
      renderGenerationProcess(deploymentReplay());
      renderDeploymentMetrics(deploymentReplay());
      renderAssignmentTable(deploymentReplay());
      populateReplayTasks(document.getElementById("methodSelect").value);
      drawReplay();
      if (button) {{
        button.disabled = true;
        button.textContent = "生成 DAG...";
      }}
      const replay = DEPLOYMENT_REPLAYS[index] || {{}};
      if (hint) {{
        hint.textContent = `正在解析任务并生成子任务 DAG：${{replay.scenario_name || "部署任务"}}...`;
      }}
      dispatchTimer = setTimeout(() => {{
        try {{
          dispatchGenerating = false;
          dispatchExecuted = true;
          finishButton();
          if (hint) {{
            const response = replay.response_time_ms ? `，部署响应 ${{(Number(replay.response_time_ms) / 1000).toFixed(2)}}s` : "";
            const deadline = replay.deadline_s ? `，定义时限 ${{secondsText(replay.deadline_s)}}` : "";
            hint.textContent = `已生成：${{replay.scenario_name || "部署任务"}}；复用已训练 MAPPO checkpoint${{response}}${{deadline}}。`;
          }}
          selectReplay(index, false, false);
          rememberScenario(DEPLOYMENT_REPLAYS[index]);
          toggleReplay();
        }} catch (err) {{
          dispatchGenerating = false;
          dispatchExecuted = true;
          finishButton();
          if (hint) hint.textContent = "已生成 DAG；动态图播放初始化异常，请点击右侧播放按钮重试。";
          console.error(err);
        }}
      }}, DISPATCH_DELAY_MS);
    }}

    function renderAgentLegend(replay) {{
      const root = document.getElementById("agentLegend");
      if (!root) return;
      const fallback = [
        {{code: "R0", name: "轻载高速机器人", role: "高速巡检 / 小件转运", mass: 1, max_v: 5, load_limit: 5}},
        {{code: "R1", name: "中载协同机器人", role: "通用搬运 / 协同避障", mass: 3, max_v: 3, load_limit: 12}},
        {{code: "R2", name: "重载稳定机器人", role: "重载补货 / 稳定通行", mass: 5, max_v: 2, load_limit: 20}},
      ];
      const profiles = replay && replay.agent_profiles && replay.agent_profiles.length ? replay.agent_profiles : fallback;
      root.innerHTML = "";
      profiles.forEach((profile, index) => {{
        const item = document.createElement("div");
        item.className = "agent-item";
        const marker = document.createElement("div");
        marker.className = `agent-marker r${{index}}`;
        const text = document.createElement("div");
        const code = profile.code || ("R" + index);
        text.innerHTML = `<strong>${{esc(code)}} · ${{esc(profile.name || "异构机器人")}}</strong><span>${{esc(profile.role || "协同执行")}}</span><span>mass=${{fmt(Number(profile.mass))}} · max_v=${{fmt(Number(profile.max_v))}}m/s · load=${{fmt(Number(profile.load_limit))}}kg</span>`;
        item.appendChild(marker);
        item.appendChild(text);
        root.appendChild(item);
      }});
    }}

    function renderModelCard(replay) {{
      const root = document.getElementById("modelCard");
      if (!root) return;
      const model = replay && replay.model ? replay.model : null;
      if (!model) {{
        root.innerHTML = `<strong>强化学习模型</strong><span>等待部署 replay 数据。</span>`;
        return;
      }}
      const params = Number(model.total_params || 0);
      const actor = Number(model.actor_params || 0);
      const critic = Number(model.critic_params || 0);
      const warehouse = replay ? replayWarehouseLabel(replayWarehouseKey(replay)) : "当前仓库";
      root.innerHTML = `
        <strong>${{esc(model.name || "MAPPO")}} · 已训练策略</strong>
        <span>${{esc(warehouse)}} · ${{esc(model.execution || "集中训练，分散执行")}}</span>
        <div class="param">${{params ? params.toLocaleString("zh-CN") : "--"}}</div>
        <span>Actor ${{actor ? actor.toLocaleString("zh-CN") : "--"}} · Critic ${{critic ? critic.toLocaleString("zh-CN") : "--"}}</span>
      `;
    }}

    function taskForFrame(replay, frame) {{
      const frames = replay && Array.isArray(replay.task_frames) ? replay.task_frames : [];
      const found = frames.find(item => frame >= Number(item.start_frame || 0) && frame <= Number(item.end_frame || 0));
      if (found) return found;
      const tasks = replay && Array.isArray(replay.tasks) ? replay.tasks : [];
      return tasks.length ? {{
        task_id: tasks[0].id,
        desc: tasks[0].desc,
        target: tasks[0].target,
        start_frame: 0,
        end_frame: Math.max(0, (replay.points || []).length - 1),
      }} : null;
    }}

    function updateReplayReadout(replay, activeTask, frame, maxFrame, avgDist) {{
      if (!dispatchExecuted) {{
        const text = dispatchGenerating ? "生成中" : "待执行";
        document.getElementById("simTimeCard").textContent = text;
        document.getElementById("frameCard").textContent = text;
        document.getElementById("targetCard").textContent = text;
        document.getElementById("distCard").textContent = text;
        return;
      }}
      document.getElementById("simTimeCard").textContent = `${{(frame * SIM_DT).toFixed(1)}}s`;
      document.getElementById("frameCard").textContent = maxFrame ? `${{Math.round(frame / maxFrame * 100)}}%` : "0%";
      if (!replay || !activeTask) {{
        document.getElementById("targetCard").textContent = "--";
        document.getElementById("distCard").textContent = "--";
        return;
      }}
      const target = activeTask.target || [];
      document.getElementById("targetCard").textContent = `T${{activeTask.task_id || activeTask.id}} · ${{interactionLabel(activeTask)}}`;
      document.getElementById("distCard").textContent = Number.isFinite(avgDist) ? `${{avgDist.toFixed(2)}}m` : "--";
    }}

    function populateReplayTasks(method) {{
      const slider = document.getElementById("replaySlider");
      const status = document.getElementById("replayStatus");
      const readout = document.querySelector(".demo-readout");
      slider.style.display = dispatchExecuted ? "" : "none";
      if (readout) readout.style.display = dispatchExecuted ? "" : "none";
      if (!dispatchExecuted) {{
        slider.max = 0;
        slider.value = 0;
        replayFrame = 0;
        status.textContent = dispatchGenerating ? "正在生成 DAG 与部署轨迹..." : "等待执行分配";
        updateReplayReadout(null, null, 0, 0, NaN);
        return;
      }}
      const replay = currentReplay(method);
      if (!replay || !replay.points.length) {{
        slider.max = 0;
        slider.value = 0;
        replayFrame = 0;
        status.textContent = "暂无可回放轨迹";
        updateReplayReadout(null, null, 0, 0, NaN);
        return;
      }}
      const maxFrame = Math.max(0, replay.points.length - 1);
      replayFrame = Math.min(replayFrame, maxFrame);
      slider.max = maxFrame;
      slider.value = replayFrame;
      const seconds = replay.response_time_ms ? ` · 响应${{(replay.response_time_ms / 1000).toFixed(2)}}s` : "";
      status.textContent = `${{replay.sourceLabel}} · ${{replay.method}} · ${{replay.task_frames.length || replay.tasks.length}}个子任务${{seconds}}`;
    }}

    function stopReplay() {{
      replayPlaying = false;
      if (replayTimer) {{
        clearInterval(replayTimer);
        replayTimer = null;
      }}
      const button = document.getElementById("replayPlayBtn");
      if (button) button.textContent = "播放";
    }}

    function toggleReplay() {{
      const method = document.getElementById("methodSelect").value;
      const replay = currentReplay(method);
      if (!dispatchExecuted) return;
      if (!replay || !replay.points.length) return;
      if (replayPlaying) {{
        stopReplay();
        return;
      }}

      replayPlaying = true;
      document.getElementById("replayPlayBtn").textContent = "暂停";
      const maxFrame = Math.max(0, replay.points.length - 1);
      const stride = Math.max(1, Math.ceil(maxFrame / 180));
      if (replayFrame >= maxFrame) replayFrame = 0;
      drawReplay();
      replayTimer = setInterval(() => {{
        replayFrame += stride;
        if (replayFrame >= maxFrame) {{
          replayFrame = maxFrame;
          drawReplay();
          stopReplay();
          return;
        }}
        drawReplay();
      }}, 60);
    }}

    function drawReplay() {{
      const canvas = document.getElementById("replayCanvas");
      const ctx = canvas.getContext("2d");
      const W = canvas.width, H = canvas.height;
      const method = document.getElementById("methodSelect").value;
      const replay = currentReplay(method);
      const slider = document.getElementById("replaySlider");
      const pad = 42;
      const side = Math.min(W - 2 * pad, H - 118);
      const ox = pad, oy = 58;
      const scale = side / 20;
      const toX = x => ox + x * scale;
      const toY = y => oy + (20 - y) * scale;
      const agentColors = ["#2563eb", "#f59e0b", "#059669", "#7c3aed", "#0891b2"];

      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = "#111827";
      ctx.font = "700 16px Arial";
      const warehouseTitle = replay ? replayWarehouseLabel(replayWarehouseKey(replay)) : replayWarehouseLabel(activeWarehouse);
      ctx.fillText(`整体任务连续回放 · ${{warehouseTitle}} · ${{replay && replay.scenario_name ? replay.scenario_name : method}}`, ox, 28);
      ctx.fillStyle = "#667085";
      ctx.font = "12px Arial";
      const timingText = replay && dispatchExecuted
        ? `dt=${{SIM_DT.toFixed(1)}}s · 执行${{secondsText(replay.execution_time_s)}} · 定义时限${{secondsText(replay.deadline_s)}} · 响应${{(Number(replay.response_time_ms || 0) / 1000).toFixed(2)}}s`
        : `dt=${{SIM_DT.toFixed(1)}}s；训练完成后只做 checkpoint 部署推理。`;
      ctx.fillText(timingText, ox, 47);

      if (!dispatchExecuted) {{
        ctx.fillStyle = "#f8fafc";
        ctx.fillRect(ox, oy, side, side);
        ctx.strokeStyle = "#d9dee7";
        ctx.lineWidth = 1;
        ctx.strokeRect(ox, oy, side, side);
        ctx.fillStyle = "#111827";
        ctx.font = "700 22px Arial";
        ctx.textAlign = "center";
        ctx.fillText(dispatchGenerating ? "正在生成子任务 DAG..." : "等待执行分配", ox + side / 2, oy + side / 2 - 10);
        ctx.fillStyle = "#667085";
        ctx.font = "13px Arial";
        ctx.fillText(dispatchGenerating ? "语义分解、异构分配与 checkpoint 部署推理中" : "选择或输入任务后点击左侧按钮", ox + side / 2, oy + side / 2 + 18);
        ctx.textAlign = "left";
        updateReplayReadout(null, null, 0, 0, NaN);
        return;
      }}

      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(ox, oy, side, side);
      ctx.strokeStyle = "#d9dee7";
      ctx.lineWidth = 1;
      ctx.strokeRect(ox, oy, side, side);
      for (let i = 1; i < 20; i++) {{
        ctx.globalAlpha = i % 5 === 0 ? 0.35 : 0.14;
        ctx.beginPath();
        ctx.moveTo(toX(i), oy);
        ctx.lineTo(toX(i), oy + side);
        ctx.moveTo(ox, toY(i));
        ctx.lineTo(ox + side, toY(i));
        ctx.stroke();
      }}
      ctx.globalAlpha = 1;

      const maxFrameForTask = replay && Array.isArray(replay.points) ? Math.max(0, replay.points.length - 1) : 0;
      replayFrame = Math.max(0, Math.min(replayFrame, maxFrameForTask));
      const activeTask = replay ? taskForFrame(replay, replayFrame) : null;
      const activeShelves = shelfNamesForTask(activeTask);

      const replayShelves = replay && Array.isArray(replay.warehouse_obstacles) && replay.warehouse_obstacles.length
        ? replay.warehouse_obstacles
        : null;
      const shelves = replayShelves || DATA.config.warehouse_obstacles || [
        {{name: "S1", x1: 6.0, y1: 2.0, x2: 7.2, y2: 8.4}},
        {{name: "S2", x1: 9.3, y1: 2.0, x2: 10.7, y2: 7.5}},
        {{name: "S3", x1: 12.8, y1: 2.0, x2: 14.0, y2: 8.4}},
        {{name: "S4", x1: 6.0, y1: 11.6, x2: 7.2, y2: 18.0}},
        {{name: "S5", x1: 9.3, y1: 12.5, x2: 10.7, y2: 18.0}},
        {{name: "S6", x1: 12.8, y1: 11.6, x2: 14.0, y2: 18.0}},
        {{name: "PACK", x1: 9.0, y1: 9.0, x2: 11.0, y2: 11.0}},
      ];
      shelves.forEach((shelf, index) => {{
        const x = toX(shelf.x1);
        const y = toY(shelf.y2);
        const w = (shelf.x2 - shelf.x1) * scale;
        const h = (shelf.y2 - shelf.y1) * scale;
        const activeShelf = activeShelves.has(String(shelf.name || ""));
        ctx.fillStyle = activeShelf ? "rgba(15,118,110,.23)" : (shelf.name === "PACK" ? "rgba(214,39,40,.16)" : "rgba(80,80,80,.17)");
        ctx.fillRect(x, y, w, h);
        ctx.strokeStyle = activeShelf ? "#0f766e" : (shelf.name === "PACK" ? "#b42318" : "#475467");
        ctx.lineWidth = activeShelf ? 2.5 : 1;
        ctx.strokeRect(x, y, w, h);
        if (index % 2 === 0 || shelf.name === "PACK" || activeShelf) {{
          ctx.fillStyle = "#1f2937";
          ctx.font = activeShelf ? "700 11px Arial" : "10px Arial";
          ctx.fillText(shelf.name || "S", x + 3, y + 12);
        }}
      }});

      const targetColors = ["#9467bd", "#8c564b", "#17becf", "#bcbd22", "#e377c2"];
      const replayTasks = (replay && replay.tasks && replay.tasks.length) ? replay.tasks : (DATA.config.tasks || []);
      replayTasks.forEach((task, i) => {{
        const activeId = activeTask ? Number(activeTask.task_id || activeTask.id) : null;
        const isActive = activeId !== null && Number(task.id) === activeId;
        ctx.globalAlpha = isActive ? 1 : 0.35;
        ctx.fillStyle = isActive ? "#ef4444" : targetColors[i % targetColors.length];
        star(ctx, toX(task.target[0]), toY(task.target[1]), isActive ? 8 : 5, isActive ? 16 : 10, 5);
        ctx.globalAlpha = 1;
        ctx.fillStyle = isActive ? "#111827" : "#667085";
        ctx.font = isActive ? "700 12px Arial" : "11px Arial";
        ctx.fillText(`T${{task.id}}`, toX(task.target[0]) + 10, toY(task.target[1]) - 8);
      }});
      if (activeTask) {{
        const label = interactionLabel(activeTask);
        const targets = activeTask.agent_targets || [];
        (Array.isArray(targets) ? targets : Object.values(targets)).forEach((target, index) => {{
          if (!target) return;
          const x = toX(target[0]);
          const y = toY(target[1]);
          ctx.strokeStyle = agentColors[index % agentColors.length];
          ctx.fillStyle = "#ffffff";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(x, y, 6, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }});
        const target = activeTask.target || [];
        if (target.length >= 2) {{
          const bx = toX(target[0]) + 12;
          const by = toY(target[1]) + 14;
          ctx.fillStyle = "rgba(15, 118, 110, .92)";
          ctx.fillRect(bx, by - 14, Math.max(38, label.length * 14), 20);
          ctx.fillStyle = "#ffffff";
          ctx.font = "700 12px Arial";
          ctx.fillText(label, bx + 8, by);
        }}
      }}

      if (!replay || !replay.points.length) {{
        ctx.fillStyle = "#667085";
        ctx.font = "13px Arial";
        ctx.fillText("No trajectory data available.", ox + 16, oy + 28);
        slider.max = 0;
        slider.value = 0;
        updateReplayReadout(null, null, 0, 0, NaN);
        return;
      }}

      const maxFrame = Math.max(0, replay.points.length - 1);
      replayFrame = Math.max(0, Math.min(replayFrame, maxFrame));
      slider.max = maxFrame;
      slider.value = replayFrame;
      const target = (activeTask && activeTask.target) || [15, 15];
      const current = replay.points[replayFrame] || replay.points[0] || [];
      const start = replay.points[0] || current;
      const distances = [];

      for (let a = 0; a < current.length; a++) {{
        const color = agentColors[a % agentColors.length];
        ctx.save();
        ctx.strokeStyle = color;
        ctx.globalAlpha = 0.22;
        ctx.lineWidth = 2;
        ctx.beginPath();
        let hasPoint = false;
        for (let i = 0; i <= replayFrame; i++) {{
          const p = replay.points[i] && replay.points[i][a];
          if (!p) continue;
          const x = toX(p[0]), y = toY(p[1]);
          if (!hasPoint) {{
            ctx.moveTo(x, y);
            hasPoint = true;
          }} else {{
            ctx.lineTo(x, y);
          }}
        }}
        ctx.stroke();
        ctx.restore();

        const p0 = start[a] || current[a];
        if (p0) {{
          drawAgentMarker(ctx, toX(p0[0]), toY(p0[1]), a, color, 5, 0.22);
        }}

        const p = current[a];
        if (!p) continue;
        const dist = Math.hypot(p[0] - target[0], p[1] - target[1]);
        distances.push(dist);
        drawAgentMarker(ctx, toX(p[0]), toY(p[1]), a, color, 9, 1);
        ctx.fillStyle = color;
        ctx.font = "700 12px Arial";
        ctx.fillText(`R${{a}}`, toX(p[0]) + 10, toY(p[1]) + 4);
      }}

      if (activeTask && Array.isArray(activeTask.required_agents)) {{
        ctx.save();
        ctx.setLineDash([5, 5]);
        activeTask.required_agents.forEach(rawId => {{
          const id = Number(rawId);
          const p = current[id];
          const agentTarget = agentTargetForTask(activeTask, id) || target;
          if (!p || !agentTarget) return;
          ctx.strokeStyle = agentColors[id % agentColors.length];
          ctx.globalAlpha = 0.34;
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(toX(p[0]), toY(p[1]));
          ctx.lineTo(toX(agentTarget[0]), toY(agentTarget[1]));
          ctx.stroke();
        }});
        ctx.restore();
      }}

      const hasCargo = replay && (replay.task_frames || []).some(item =>
        String(item.interaction || "").toLowerCase() === "pick" && replayFrame >= Number(item.start_frame || 0)
      );
      if (hasCargo && current[2]) {{
        const cargo = current[2];
        const cx = toX(cargo[0]) - 6;
        const cy = toY(cargo[1]) - 19;
        ctx.fillStyle = "#a16207";
        ctx.fillRect(cx, cy, 13, 10);
        ctx.strokeStyle = "#713f12";
        ctx.strokeRect(cx, cy, 13, 10);
      }}

      const panelX = ox + side + 22;
      const panelW = W - panelX - pad;
      if (panelW >= 185) {{
        const lines = [
          ["仓库", replayWarehouseLabel(replayWarehouseKey(replay))],
          ["阶段", activeTask ? `${{interactionLabel(activeTask)}} · T${{activeTask.task_id || activeTask.id}}` : "执行中"],
          ["参与", activeTask && activeTask.required_agents ? activeTask.required_agents.map(id => `R${{id}}`).join(" + ") : "R0 + R1 + R2"],
          ["模型", replay.model && replay.model.total_params ? `${{Number(replay.model.total_params).toLocaleString("zh-CN")}} 参数` : "MAPPO checkpoint"],
          ["节点", `${{(replay.task_frames || replay.tasks || []).length}} 个DAG节点`],
          ["间距", replay.min_obstacle_clearance ? `${{Number(replay.min_obstacle_clearance).toFixed(2)}}m` : "--"],
        ];
        ctx.fillStyle = "#ffffff";
        ctx.strokeStyle = "#d8e0ea";
        ctx.lineWidth = 1;
        roundRect(ctx, panelX, oy, panelW, 214, 10);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = "#0f3f3b";
        ctx.font = "700 13px Arial";
        ctx.fillText("部署状态", panelX + 12, oy + 24);
        lines.forEach((row, i) => {{
          const y = oy + 52 + i * 25;
          ctx.fillStyle = "#64748b";
          ctx.font = "11px Arial";
          ctx.fillText(row[0], panelX + 12, y);
          ctx.fillStyle = "#172033";
          ctx.font = "700 12px Arial";
          ctx.fillText(compactText(row[1], 18), panelX + 58, y);
        }});
      }}

      const progress = maxFrame ? replayFrame / maxFrame : 0;
      const barY = oy + side + 26;
      ctx.fillStyle = "#e5e7eb";
      ctx.fillRect(ox, barY, side, 9);
      ctx.fillStyle = COLORS[replay.method] || COLORS[method] || "#2563eb";
      ctx.fillRect(ox, barY, side * progress, 9);
      (replay.task_frames || []).forEach(item => {{
        const x = ox + side * (Number(item.start_frame || 0) / Math.max(maxFrame, 1));
        ctx.fillStyle = "#ffffff";
        ctx.fillRect(x - 1, barY - 2, 2, 13);
      }});
      ctx.fillStyle = "#667085";
      ctx.font = "12px Arial";
      const taskLabel = activeTask ? `Task ${{activeTask.task_id || activeTask.id}} · ${{activeTask.desc || ""}}` : "Task";
      ctx.fillText(`${{taskLabel}} · ${{replayFrame}}/${{maxFrame}} step · 当前执行 ${{(replayFrame * SIM_DT).toFixed(1)}}s`, ox, barY + 28);

      const avgDist = avg(distances);
      updateReplayReadout(replay, activeTask, replayFrame, maxFrame, avgDist);
    }}

    function roundRect(ctx, x, y, width, height, radius) {{
      const r = Math.min(radius, width / 2, height / 2);
      ctx.beginPath();
      ctx.moveTo(x + r, y);
      ctx.lineTo(x + width - r, y);
      ctx.quadraticCurveTo(x + width, y, x + width, y + r);
      ctx.lineTo(x + width, y + height - r);
      ctx.quadraticCurveTo(x + width, y + height, x + width - r, y + height);
      ctx.lineTo(x + r, y + height);
      ctx.quadraticCurveTo(x, y + height, x, y + height - r);
      ctx.lineTo(x, y + r);
      ctx.quadraticCurveTo(x, y, x + r, y);
      ctx.closePath();
    }}

    function drawAgentMarker(ctx, x, y, index, color, size = 8, alpha = 1) {{
      ctx.save();
      ctx.globalAlpha = alpha;
      ctx.strokeStyle = color;
      ctx.fillStyle = "#ffffff";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      if (index % 3 === 0) {{
        ctx.arc(x, y, size, 0, Math.PI * 2);
      }} else if (index % 3 === 1) {{
        ctx.moveTo(x, y - size);
        ctx.lineTo(x + size, y);
        ctx.lineTo(x, y + size);
        ctx.lineTo(x - size, y);
        ctx.closePath();
      }} else {{
        ctx.rect(x - size * 0.82, y - size * 0.82, size * 1.64, size * 1.64);
      }}
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }}

    function renderSummaryTable() {{
      const table = document.getElementById("summaryTable");
      table.className = "compact-table";
      const columns = ["method", "task_id", "success", "completion_score", "violation_rate", "eureka_score", "candidates_evaluated"];
      table.innerHTML = `<thead><tr>${{columns.map(c => `<th>${{c}}</th>`).join("")}}</tr></thead>`;
      const body = document.createElement("tbody");
      DATA.summary.forEach(row => {{
        const tr = document.createElement("tr");
        columns.forEach(c => {{
          const td = document.createElement("td");
          const v = row[c];
          td.textContent = formatCell(c, v);
          tr.appendChild(td);
        }});
        body.appendChild(tr);
      }});
      table.appendChild(body);
    }}

    function renderRewardTaskSelect(method) {{
      const select = document.getElementById("rewardTaskSelect");
      if (!select) return;
      const previous = select.value || "all";
      const rows = methodCandidates(method);
      const taskIds = [...new Set(rows.map(row => String(row.task_id ?? "")).filter(Boolean))]
        .sort((a, b) => Number(a) - Number(b));
      select.innerHTML = "";
      const all = document.createElement("option");
      all.value = "all";
      all.textContent = `全部任务 · ${{rows.length}} 个候选`;
      select.appendChild(all);
      taskIds.forEach(taskId => {{
        const count = rows.filter(row => String(row.task_id ?? "") === taskId).length;
        const selectedCount = rows.filter(row => String(row.task_id ?? "") === taskId && truthy(row.selected)).length;
        const option = document.createElement("option");
        option.value = taskId;
        option.textContent = `Task ${{taskId}} · ${{count}} 个候选${{selectedCount ? " · selected" : ""}}`;
        select.appendChild(option);
      }});
      select.value = taskIds.includes(previous) ? previous : "all";
    }}

    function renderRewardSearchTable(method) {{
      const table = document.getElementById("rewardSearchTable");
      table.className = "compact-table";
      const hint = document.getElementById("rewardSearchHint");
      const allRows = DATA.reward_search.filter(row => row.method === method);
      const scopedRows = rewardRowsForView(method);
      const rows = scopedRows
        .slice()
        .sort((a, b) => Number(truthy(b.selected)) - Number(truthy(a.selected)) || Number(b.eureka_score || 0) - Number(a.eureka_score || 0))
        .slice(0, selectedRewardTask() === "all" ? 14 : 24);
      if (hint) hint.textContent = allRows.length
        ? `当前视图：${{selectedRewardTask() === "all" ? "全部任务" : "Task " + selectedRewardTask()}}，展示 selected 和高分候选 ${{rows.length}} / ${{scopedRows.length}} 条；该方法共 ${{allRows.length}} 条候选。`
        : "暂无 Eureka 奖励搜索记录。";
      const columns = ["task_id", "iter", "score", "violation", "wm", "selected", "status"];
      table.innerHTML = `<thead><tr>${{columns.map(c => `<th>${{c}}</th>`).join("")}}</tr></thead>`;
      const body = document.createElement("tbody");
      rows.forEach(row => {{
        const tr = document.createElement("tr");
        if (truthy(row.selected)) tr.className = "selected-row";
        const verdict = wmVerdict(row);
        const values = [
          row.task_id,
          `${{row.reward_iteration || "-"}}/${{row.reward_sample || "-"}}`,
          fmt(row.eureka_score),
          pct(Number(row.violation_rate || 0)),
          verdict.text,
          truthy(row.selected) ? "是" : "",
          row.status || "",
        ];
        values.forEach((v, i) => {{
          const td = document.createElement("td");
          if (i === 4 || i === 5 || i === 6) {{
            const span = document.createElement("span");
            span.className = `badge ${{i === 4 ? verdict.cls : i === 5 ? "info" : ""}}`;
            span.textContent = v || "-";
            td.appendChild(span);
          }} else {{
            td.textContent = v;
          }}
          tr.appendChild(td);
        }});
        body.appendChild(tr);
      }});
      table.appendChild(body);
    }}

    function renderProcessCards(method) {{
      const rows = methodCandidates(method);
      const checked = rows.filter(r => r.wm_msg && r.wm_msg !== "Skipped");
      const rejected = checked.filter(r => parseWmMetrics(r).rejected);
      const alerts = checked.filter(r => parseWmMetrics(r).alert);
      const passed = rows.filter(r => truthy(r.wm_safe));
      const reflected = rows.filter(r => String(r.reflection_feedback || "").trim().length > 0);
      const taskIds = [...new Set(rows.map(r => String(r.task_id ?? "")).filter(Boolean))];
      const perTask = taskIds.length ? rows.length / taskIds.length : 0;
      document.getElementById("candidateCard").textContent = rows.length ? `${{perTask.toFixed(perTask % 1 ? 1 : 0)}}/任务` : "--";
      document.getElementById("candidateMini").textContent = rows.length
        ? `共 ${{rows.length}} 个候选，覆盖 ${{taskIds.length}} 个任务`
        : `${{method}} 暂无候选`;
      document.getElementById("wmRejectCard").textContent = checked.length ? alerts.length : "--";
      document.getElementById("wmRejectMini").textContent = checked.length ? `${{pct(alerts.length / Math.max(checked.length, 1))}} 触发预警，不等于硬拦截` : "等待新实验数据";
      document.getElementById("wmPassCard").textContent = checked.length ? rejected.length : "--";
      document.getElementById("wmPassMini").textContent = checked.length ? `${{pct(rejected.length / Math.max(checked.length, 1))}} 训练前硬拦截，${{passed.length}} 个通过` : "等待新实验数据";
      document.getElementById("reflectionCard").textContent = reflected.length ? reflected.length : "--";
      document.getElementById("reflectionMini").textContent = reflected.length ? "反馈驱动的候选" : "第 2 轮起显示反馈";
    }}

    function renderExperimentInsights(method) {{
      const focus = methodCandidates("Ours").length ? "Ours" : method;
      const candidates = methodCandidates(focus);
      const checked = candidates.filter(r => r.wm_msg && r.wm_msg !== "Skipped");
      const rejected = checked.filter(r => parseWmMetrics(r).rejected);
      const warned = checked.filter(r => {{
        const metrics = parseWmMetrics(r);
        return !metrics.rejected && metrics.alert;
      }});
      const passed = Math.max(0, checked.length - rejected.length - warned.length);
      const flagged = rejected.length + warned.length;
      setText("wmInterceptionValue", checked.length ? `${{flagged}}/${{checked.length}}` : "--");
      setText(
        "wmInterceptionMini",
        checked.length
          ? `训练前物理校验标记 ${{flagged}} 个风险候选：${{rejected.length}} 个硬拦截，${{warned.length}} 个预警保留，${{passed}} 个直接通过。`
          : "运行 Ours 后展示 Score、RouteRisk、硬违规与拦截结论。"
      );

      const oursRows = methodRows("Ours");
      const vanillaRows = methodRows("Vanilla-Eureka");
      const taskCount = Math.max(new Set(oursRows.map(r => String(r.task_id ?? ""))).size, (DATA.config.tasks || []).length, 1);
      const oursComp = oursRows.length ? coverageAdjustedCompletion("Ours") : NaN;
      const vanillaComp = vanillaRows.length ? coverageAdjustedCompletion("Vanilla-Eureka") : NaN;
      const gain = Number.isFinite(oursComp) && Number.isFinite(vanillaComp) ? (oursComp - vanillaComp) * 100 : NaN;
      const oursAse = cumulativeAse("Ours");
      const aseText = Number.isFinite(oursAse) ? `ΣASE ${{oursAse.toFixed(0)}} step` : "ΣASE 随实验汇总统计";
      setText("dagSparseValue", Number.isFinite(gain) ? `${{gain >= 0 ? "+" : ""}}${{gain.toFixed(1)}}pp` : `${{taskCount}}段`);
      setText(
        "dagSparseMini",
        Number.isFinite(gain)
          ? `DAG 将长任务拆成 ${{taskCount}} 个可学习子目标；按完整任务覆盖口径，Ours 较 Vanilla-Eureka 提升 ${{gain.toFixed(1)}} 个百分点，${{aseText}}。`
          : `DAG 将长程任务拆成 ${{taskCount}} 个阶段目标，逐段给奖励反馈，避免只有最终送达才有信号。`
      );

      const selected = candidates.filter(r => truthy(r.selected));
      const retained = checked.length ? checked.length - rejected.length : 0;
      const retainedRate = checked.length ? retained / checked.length : NaN;
      setText("candidateToleranceValue", Number.isFinite(retainedRate) ? pct(retainedRate) : "--");
      setText(
        "candidateToleranceMini",
        checked.length
          ? `${{focus}} 校验 ${{checked.length}} 个奖励候选，非硬拦截保留 ${{retained}} 个；其中 PASS-WARN ${{warned.length}} 个作为边界样本继续进入训练与 Reflection，已选中 ${{selected.length}} 个。`
          : "多候选奖励搜索用于在失败候选外保留可替代方案。"
      );
    }}

    function renderWmEvents(method) {{
      const root = document.getElementById("wmEvents");
      root.innerHTML = "";
      const rows = methodCandidates(method)
        .filter(r => r.wm_msg && r.wm_msg !== "Skipped")
        .sort((a, b) => {{
          const mb = parseWmMetrics(b);
          const ma = parseWmMetrics(a);
          return Number(mb.rejected) - Number(ma.rejected)
            || Number(mb.alert) - Number(ma.alert)
            || mb.routeRisk - ma.routeRisk
            || mb.avgRisk - ma.avgRisk;
        }})
        .slice(0, 6);
      if (!rows.length) {{
        const empty = document.createElement("div");
        empty.className = "wm-item";
        empty.innerHTML = "<div class='wm-title'>暂无世界模型校验记录</div><div class='wm-reason'>运行 Ours 或带世界模型的实验后会显示拦截/通过原因。</div>";
        root.appendChild(empty);
        return;
      }}
      rows.forEach(row => {{
        const item = document.createElement("div");
        item.className = "wm-item";
        const verdict = wmVerdict(row);
        const metrics = parseWmMetrics(row);

        const head = document.createElement("div");
        head.className = "wm-head";
        const title = document.createElement("div");
        title.className = "wm-title";
        title.textContent = `Task ${{row.task_id}} · I${{row.reward_iteration || "-"}}/S${{row.reward_sample || "-"}}`;
        const badge = document.createElement("span");
        badge.className = `badge ${{verdict.cls}}`;
        badge.textContent = verdict.text;
        head.appendChild(title);
        head.appendChild(badge);

        const metricsRow = document.createElement("div");
        metricsRow.className = "wm-metrics";
        [
          `score ${{metrics.score.toFixed(2)}}`,
          `avg ${{metrics.avgRisk.toFixed(2)}}`,
          `route ${{metrics.routeRisk.toFixed(2)}}`,
        ].forEach(text => {{
          const chip = document.createElement("span");
          chip.textContent = text;
          metricsRow.appendChild(chip);
        }});

        const reason = document.createElement("div");
        reason.className = "wm-reason";
        reason.textContent = compactText(row.wm_msg, 130);
        reason.title = String(row.wm_msg || "");

        item.appendChild(head);
        item.appendChild(metricsRow);
        item.appendChild(reason);
        root.appendChild(item);
      }});
    }}

    function renderCandidateOptions(method) {{
      const select = document.getElementById("candidateSelect");
      const rows = rewardRowsForView(method);
      select.innerHTML = "";
      if (!rows.length) {{
        const option = document.createElement("option");
        option.value = "";
        option.textContent = "当前任务暂无候选 reward";
        select.appendChild(option);
        renderRewardCode("");
        return;
      }}
      rows.forEach((row, index) => {{
        const option = document.createElement("option");
        option.value = String(index);
        const mark = truthy(row.selected) ? " *" : "";
        option.textContent = `Task ${{row.task_id}} · I${{row.reward_iteration || "-"}} S${{row.reward_sample || "-"}} · score ${{fmt(row.eureka_score)}}${{mark}}`;
        select.appendChild(option);
      }});
      const selectedIndex = Math.max(0, rows.findIndex(r => truthy(r.selected)));
      select.value = String(selectedIndex);
      renderRewardCode(select.value);
    }}

    function renderRewardCode(indexText) {{
      const method = document.getElementById("methodSelect").value;
      const rows = rewardRowsForView(method);
      const index = Number(indexText || 0);
      const row = rows[index];
      const box = document.getElementById("rewardCodeBox");
      const meta = document.getElementById("rewardCodeMeta");
      if (!row) {{
        if (meta) meta.textContent = "暂无候选。";
        box.textContent = "暂无候选奖励代码。运行新的 Eureka reward search 后会显示每个 custom_reward 候选。";
        return;
      }}
      if (meta) {{
        meta.textContent = `Task ${{row.task_id}} · Iter ${{row.reward_iteration || "-"}}/${{row.reward_sample || "-"}} · score ${{fmt(row.eureka_score)}} · violation ${{pct(Number(row.violation_rate || 0))}} · ${{truthy(row.selected) ? "selected" : "candidate"}}`;
      }}
      box.textContent = row.reward_code || row.reward_params || "该候选没有记录 reward_code。";
    }}

    function renderReflectionTable(method) {{
      const table = document.getElementById("reflectionTable");
      table.className = "compact-table";
      const hint = document.getElementById("reflectionHint");
      const columns = ["task", "iter", "feedback", "selected"];
      table.innerHTML = `<thead><tr>${{columns.map(c => `<th>${{c}}</th>`).join("")}}</tr></thead>`;
      const body = document.createElement("tbody");
      const allRows = methodCandidates(method).filter(r => String(r.reflection_feedback || "").trim().length > 0);
      const rows = allRows.slice(-12).reverse();
      if (hint) hint.textContent = allRows.length
        ? `展示最近 ${{rows.length}} 条反馈，长文本已折叠为两行，悬停可看完整内容。`
        : "暂无 reflection 反馈记录；reward_iterations >= 2 后会显示上一轮最优候选如何指导下一轮。";
      if (!rows.length) {{
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = columns.length;
        td.textContent = "暂无 reflection 反馈记录；reward_iterations >= 2 后会显示上一轮最优候选如何指导下一轮。";
        tr.appendChild(td);
        body.appendChild(tr);
      }} else {{
        rows.forEach(row => {{
          const tr = document.createElement("tr");
          if (truthy(row.selected)) tr.className = "selected-row";

          const taskTd = document.createElement("td");
          taskTd.textContent = row.task_id ?? "";
          tr.appendChild(taskTd);

          const iterTd = document.createElement("td");
          iterTd.textContent = `${{row.reward_iteration || "-"}}/${{row.reward_sample || "-"}}`;
          tr.appendChild(iterTd);

          const feedbackTd = document.createElement("td");
          feedbackTd.className = "text-cell";
          const span = document.createElement("span");
          span.className = "clamp";
          span.textContent = compactText(row.reflection_feedback, 260);
          span.title = String(row.reflection_feedback || "");
          feedbackTd.appendChild(span);
          tr.appendChild(feedbackTd);

          const selectedTd = document.createElement("td");
          const badge = document.createElement("span");
          badge.className = `badge ${{truthy(row.selected) ? "info" : ""}}`;
          badge.textContent = truthy(row.selected) ? "是" : "-";
          selectedTd.appendChild(badge);
          tr.appendChild(selectedTd);

          body.appendChild(tr);
        }});
      }}
      table.appendChild(body);
    }}

    function renderInstruction() {{
      const box = document.getElementById("rawInstruction");
      if (!box) return;
      const replay = deploymentReplay() || {{}};
      if (box) box.textContent = replay.instruction || DATA.config.instruction || "未记录原始任务指令";
    }}

    function renderDag() {{
      const root = document.getElementById("taskDag");
      const source = document.getElementById("dagSource");
      const replay = deploymentReplay() || {{}};
      const tasks = Array.isArray(replay.tasks) && replay.tasks.length ? replay.tasks : (DATA.config.tasks || []);
      root.innerHTML = "";
      if (source) {{
        if (!dispatchExecuted) {{
          source.textContent = dispatchGenerating ? "正在生成：语义解析与 DAG 拆分中" : "点击“执行分配”后现场生成";
          if (dispatchGenerating) {{
            ["语义解析", "依赖构建", "异构分配"].forEach((label, index) => {{
              if (index > 0) {{
                const arrow = document.createElement("div");
                arrow.className = "arrow";
                arrow.textContent = "→";
                root.appendChild(arrow);
              }}
              const item = document.createElement("div");
              item.className = "task";
              item.innerHTML = `<strong>${{label}}</strong><span>根据当前总任务生成中...</span>`;
              root.appendChild(item);
            }});
          }}
          return;
        }}
        const dagSource = DATA.config.dag_source || DATA.config.task_dag_source || (DATA.config.online_task_dag ? "llm_deepseek" : "fixed_config");
        source.textContent = Array.isArray(replay.tasks) && replay.tasks.length
          ? "来源：部署推理任务配置，复用已训练 MAPPO checkpoint"
          : (dagSource === "llm_deepseek"
            ? "来源：LLM 在线语义分解生成"
            : "来源：实验配置固定 DAG，用于可复现实验对照");
      }} else if (!dispatchExecuted) {{
        return;
      }}
      tasks.forEach((task, index) => {{
        if (index > 0) {{
          const arrow = document.createElement("div");
          arrow.className = "arrow";
          arrow.textContent = "→";
          root.appendChild(arrow);
        }}
        const item = document.createElement("div");
        item.className = "task";
        const target = task.target || ["?", "?"];
        const deps = Array.isArray(task.depends_on) && task.depends_on.length ? `依赖 T${{task.depends_on.join("/T")}}` : "起始节点";
        item.innerHTML = `<strong>Task ${{task.id}} · ${{task.type || "Task"}}</strong><span>${{esc(task.desc || "")}}</span><span>${{esc(requiredRobotText(task, replay.agent_profiles || []))}} · ${{esc(interactionLabel(task))}} · ${{deps}} · (${{coord(target[0])}}, ${{coord(target[1])}})</span>`;
        root.appendChild(item);
      }});
    }}

    function dagComparableMethods() {{
      const taskCount = Math.max((DATA.config.tasks || []).length, 1);
      const methods = METHODS.filter(m => methodRows(m).length >= taskCount);
      return methods.length ? methods : METHODS.filter(m => methodRows(m).length > 0);
    }}

    function bestMetric(metricFn, higherBetter = true) {{
      const rows = dagComparableMethods()
        .map(method => ({{ method, value: metricFn(method) }}))
        .filter(row => Number.isFinite(row.value));
      if (!rows.length) return null;
      rows.sort((a, b) => higherBetter ? b.value - a.value : a.value - b.value);
      const value = rows[0].value;
      const methods = rows
        .filter(row => Math.abs(row.value - value) < 1e-9)
        .map(row => row.method);
      return {{ value, methods }};
    }}

    function cumulativeAse(method) {{
      const rows = methodRows(method);
      const taskCount = Math.max((DATA.config.tasks || []).length, 1);
      if (rows.length < taskCount) return NaN;
      let total = 0;
      for (const row of rows) {{
        const ase = Number(row.ase_step);
        if (!Number.isFinite(ase)) return NaN;
        total += ase;
      }}
      return total;
    }}

    function methodListText(methods) {{
      if (!methods || !methods.length) return "--";
      if (methods.length <= 2) return methods.join(" / ");
      return `${{methods.slice(0, 2).join(" / ")}} 等 ${{methods.length}} 个方法`;
    }}

    function renderMetricCompareTable(currentMethod) {{
      const table = document.getElementById("metricCompareTable");
      if (!table) return;
      table.className = "compact-table metric-table";
      const columns = ["方法", "任务范围", "节点覆盖", "成功率", "平均违规率", "全任务完成度", "ΣASE"];
      table.innerHTML = `<thead><tr>${{columns.map(c => `<th>${{c}}</th>`).join("")}}</tr></thead>`;
      const body = document.createElement("tbody");
      const taskCount = Math.max((DATA.config.tasks || []).length, 1);
      METHODS.forEach(method => {{
        const rows = methodRows(method);
        if (!rows.length) return;
        const tr = document.createElement("tr");
        if (method === currentMethod) tr.className = "selected-row";
        const scope = rows.length >= taskCount ? "完整DAG" : "无DAG基线";
        const ase = cumulativeAse(method);
        const values = [
          method,
          scope,
          `${{rows.length}}/${{taskCount}}`,
          pct(successRate(method)),
          pct(violationRate(method)),
          pct(missionCompletion(method)),
          Number.isFinite(ase) ? `${{ase.toFixed(0)}} step` : "-",
        ];
        values.forEach(value => {{
          const td = document.createElement("td");
          td.textContent = value;
          tr.appendChild(td);
        }});
        body.appendChild(tr);
      }});
      table.appendChild(body);
    }}

    function renderAll() {{
      const method = document.getElementById("methodSelect").value;
      const completionValues = Object.fromEntries(METHODS.map(m => [m, missionCompletion(m) * 100]));
      const violationValues = Object.fromEntries(METHODS.map(m => [m, violationRate(m) * 100]));
      const violationMax = nicePercentMax(Object.values(violationValues), 2);
      drawBars("barChart", "Full Mission Completion", completionValues, 100, "%");
      drawBars("safetyChart", `Hard Violation Rate · zoomed to ${{violationMax}}%`, violationValues, violationMax, "%");
      renderExperimentInsights(method);
      drawMap(method);
      populateReplayTasks(method);
      renderAgentLegend(deploymentReplay());
      renderModelCard(deploymentReplay());
      drawReplay();
      const rows = DATA.history.filter(r => r.method === method);
      drawLine("rewardChart", `Reward · ${{method}}`, rows, "reward");
      drawLine("completionChart", `Completion Score · ${{method}}`, rows, "completion_score", true);
      renderInstruction();
      renderDag();
      renderMissionBanner(deploymentReplay());
      renderGenerationProcess(deploymentReplay());
      renderDeploymentMetrics(deploymentReplay());
      renderAssignmentTable(deploymentReplay());
      renderMetricCompareTable(method);
      renderSummaryTable();
      renderRewardTaskSelect(method);
      renderRewardSearchTable(method);
      renderProcessCards(method);
      renderWmEvents(method);
      renderCandidateOptions(method);
      renderReflectionTable(method);
    }}

    setupExperimentSelect();
    setupSelect();
    setupCandidateSelect();
    setupReplayControls();
    setupTaskInteraction();
    renderAll();
  </script>
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/default")
    parser.add_argument("--out", default="dashboard.html")
    parser.add_argument("--demo-only", action="store_true", help="build a lightweight live demo dashboard without old training history data")
    parser.add_argument("--page-mode", choices=["full", "demo", "experiment"], default="full")
    parser.add_argument("--nav-target", help="relative HTML target for the header navigation button")
    parser.add_argument("--extra-replay-dir", action="append", default=[], help="additional directory containing deployment replay JSON files")
    parser.add_argument("--extra-results", action="append", default=[], help="additional experiment result directory to show in the same experiment dashboard")
    parser.add_argument("--inline-data", action="store_true", help="embed dashboard data into the HTML so the page works as a standalone file")
    args = parser.parse_args()

    results_dir = Path(args.results)
    if args.demo_only:
        summary = []
        history = []
        trajectories = []
        reward_search = []
    else:
        summary = normalize_rows(read_csv(results_dir / "summary.csv"))
        history = normalize_rows(read_csv(results_dir / "history.csv"))
        trajectories = json.loads((results_dir / "trajectories.json").read_text(encoding="utf-8"))
        reward_search = normalize_rows(read_csv_optional(results_dir / "reward_search.csv"))
    deployment_path = results_dir / "deployment_replay.json"
    deployment_replay = (
        {}
        if args.demo_only
        else (json.loads(deployment_path.read_text(encoding="utf-8")) if deployment_path.exists() else {})
    )
    deployment_replays = []
    replay_dir = results_dir / "deployment_replays"
    if replay_dir.exists():
        for replay_path in sorted(replay_dir.glob("*.json")):
            deployment_replays.append(json.loads(replay_path.read_text(encoding="utf-8")))
    for extra_dir in args.extra_replay_dir:
        replay_dir = Path(extra_dir)
        if replay_dir.exists():
            for replay_path in sorted(replay_dir.glob("*.json")):
                deployment_replays.append(json.loads(replay_path.read_text(encoding="utf-8")))
    deployment_replays.sort(key=lambda replay: 0 if replay.get("scenario_id") == "retask_inspection" else 1)
    if not deployment_replays and deployment_replay:
        deployment_replays = [deployment_replay]
    config_path = results_dir / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {"tasks": []}
    if args.demo_only and deployment_replays:
        first_replay = deployment_replays[0]
        config = {
            "instruction": first_replay.get("instruction", ""),
            "tasks": first_replay.get("tasks", []),
            "warehouse_obstacles": first_replay.get("warehouse_obstacles", []),
            "warehouse_map": first_replay.get("warehouse_map", {}),
            "sim_dt": first_replay.get("sim_dt", 0.1),
            "dag_source": "live_demo_replay",
        }

    out_path = Path(args.out)
    payload = build_payload(summary, history, trajectories, config, reward_search, deployment_replay, deployment_replays)
    if args.extra_results and not args.demo_only:
        experiment_sets = [
            {
                "label": experiment_label(payload["config"], results_dir),
                "scenario_id": payload["config"].get("scenario_id", ""),
                "scenario_name": payload["config"].get("scenario_name", ""),
                "results_dir": str(results_dir),
                "payload": payload,
            }
        ]
        for extra_results in args.extra_results:
            extra_dir = Path(extra_results)
            extra_payload = load_results_payload(extra_dir)
            experiment_sets.append(
                {
                    "label": experiment_label(extra_payload["config"], extra_dir),
                    "scenario_id": extra_payload["config"].get("scenario_id", ""),
                    "scenario_name": extra_payload["config"].get("scenario_name", ""),
                    "results_dir": str(extra_dir),
                    "payload": extra_payload,
                }
            )
        payload = dict(payload)
        payload["experiment_sets"] = experiment_sets
    data_script = build_data_script(payload)
    if args.demo_only or args.inline_data:
        data_path = None
        out_path.write_text(
            build_html(inline_data_script=data_script, page_mode=args.page_mode, nav_target=args.nav_target),
            encoding="utf-8",
        )
    else:
        data_path = out_path.with_name(f"{out_path.stem}_data.js")
        data_path.write_text(data_script, encoding="utf-8")
        out_path.write_text(build_html(data_path.name, page_mode=args.page_mode, nav_target=args.nav_target), encoding="utf-8")
    print(f"Saved dashboard to {out_path.resolve()}")
    if data_path:
        print(f"Saved dashboard data to {data_path.resolve()}")
    else:
        print("Saved dashboard data inline")


if __name__ == "__main__":
    main()
