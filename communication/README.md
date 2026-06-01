# OpenHarmony 通信适配层说明

这个目录是一个可选的部署接口样例，不参与 `experiments.py` 的训练和对比实验。

建议解释为：

- 当前仓库的核心是算法验证和面板展示，重点证明“语义 DAG 分解 + 奖励搜索 + 世界模型物理校验”有效。
- OpenHarmony 侧的软总线/Socket 属于部署适配层，负责机器人终端的发现、连接、状态上传和任务接收。
- `socket_bridge.py` 提供统一 JSON Lines 协议。真实 OpenHarmony 端可以通过 Socket 直连，也可以由软总线侧适配器把分布式消息转成同一协议。
- 通信层不写入实验指标，是为了避免网络时延、设备状态等工程变量影响算法对比结论。

示例消息：

```json
{"type":"telemetry","robot_id":"ohos-agv-01","payload":{"pos":[3.2,4.1],"battery":0.83,"load":2.0}}
```

示例运行：

```powershell
python communication/socket_bridge.py --task-file results/results_flow_warehouse/run_config.json
python communication/socket_bridge.py --probe
```
