# LingBot-VLA Robot Example 工具脚本

本目录包含 LingBot-VLA 机器人项目的全部功能入口脚本，按工作流编号排列。支持脚本已统一迁移至 [`scripts/`](scripts/) 目录。

---

## 目录结构

```
lerobot_example/
├── 1_查看端口.py           # 查找可用串口
├── 2_查看摄像头.py          # 查找可用摄像头
├── 3_摄像头测试.py          # 摄像头实时预览测试
├── 4_机械臂校准标定.py       # 机械臂零点校准
├── 5_遥操作.py             # 单臂遥操作
├── 5_2_双臂遥操作.py        # 双臂遥操作
├── 6_数据采集.py            # 单臂数据采集
├── 6_2_双臂数据采集.py       # 双臂数据采集
├── 7_回放数据集.py          # 回放已采集的数据集
├── 8_数据可视化.py          # 数据集可视化
├── 9_训练.py               # 策略训练
├── 10_推理.py              # 本地策略推理
├── lingbot-vla推理.py       # WebSocket 云端 VLA 推理（RTC 实时分块）
├── scripts/                # 支持库目录
│   ├── Params.py           # 全局硬件参数配置
│   ├── cli_utils.py        # CLI 命令执行工具
│   ├── image_tools.py      # 图像处理工具
│   ├── lerobot_robot_client.py  # WebSocket 机器人客户端核心（含 RTC）
│   ├── websocket_client_policy.py # WebSocket 策略通信封装
│   └── msgpack_numpy.py    # NumPy 数组序列化
└── README.md               # 本文档
```

---

## 工作流速查

### 1. 硬件准备

| 脚本 | 功能 | 说明 |
|------|------|------|
| `1_查看端口.py` | 列出可用串口 | 连接机械臂前，先确认串口号 |
| `2_查看摄像头.py` | 列出可用摄像头 | 确认摄像头索引及分辨率支持 |
| `3_摄像头测试.py` | 实时预览摄像头画面 | 四路摄像头2x2显示，确认相机ID |
| `4_机械臂校准标定.py` | 机械臂归零校准 | 主臂、从臂分别校准 |

运行方式：
```bash
python lerobot_example/1_查看端口.py
python lerobot_example/2_查看摄像头.py
```

---

### 2. 遥操作（Teleoperation）

用主控臂（Leader）实时控制从动臂（Follower），用于示教。

| 脚本 | 场景 |
|------|------|
| `5_遥操作.py` | 单臂遥操作（如 Koch / SO100） |
| `5_2_双臂遥操作.py` | 双臂遥操作（如 Bi-SO102） |

运行前，先在 [`scripts/Params.py`](scripts/Params.py) 中配置正确的串口和 ID。

---

### 头部舵机（可选，Bi-SO102 顶部相机）

`bi_so102_follower` 支持在左臂总线上额外挂载两个头部舵机，用于调整顶部相机视角：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--robot.head_pitch_id` | 头部俯仰舵机 ID | 不启用 |
| `--robot.head_yaw_id` | 头部偏航舵机 ID | 不启用 |
| `--robot.head_pitch_init_deg` | 俯仰初始角度 | `0.0` |
| `--robot.head_yaw_init_deg` | 偏航初始角度 | `0.0` |
| `--robot.head_use_degrees` | 头部舵机是否使用角度单位 | `False` |

使用示例（在 `5_2_双臂遥操作.py` 或 `6_2_双臂数据采集.py` 的启动参数中添加）：

```bash
--robot.head_pitch_id=8 \
--robot.head_yaw_id=9 \
--robot.head_pitch_init_deg=30.0 \
--robot.head_yaw_init_deg=0.0
```

**重要说明**：
- 头部舵机**仅用于定位顶部相机**，不会出现在观测/动作特征中，也不会被记录到数据集。
- 不指定 `head_pitch_id` / `head_yaw_id` 时，系统完全回退到原来的 7 舵机双臂模式，兼容现有脚本和标定文件。
- 指定头部舵机后，需要重新标定**左臂**（头部舵机随左臂一起标定）。

---

### 3. 数据采集

将遥操作过程记录为 LeRobot 数据集，供后续训练使用。

| 脚本 | 场景 |
|------|------|
| `6_数据采集.py` | 单臂数据采集 |
| `6_2_双臂数据采集.py` | 双臂数据采集 |

数据集默认保存到 `dataset/YYMMDDHHMMSS/` 目录。可通过修改脚本中的 `DATASET_PATH` 自定义路径。

---

### 4. 数据集查看与回放

| 脚本 | 功能 | 关键配置 |
|------|------|----------|
| `7_回放数据集.py` | 让机器人按录制轨迹复现动作 | `DATASET_PATH`：数据集目录；`episode`：第几轮 |
| `8_数据可视化.py` | 可视化数据集中的图像和动作曲线 | `DATASET_PATH`：数据集目录 |

---

### 5. 训练

```bash
python lerobot_example/9_训练.py
```

关键配置项（在脚本内修改）：
- `DATASET_PATH`：训练用的本地数据集路径
- `POLICY_OUTPUT_PATH`：训练权重保存路径

---

### 6. 推理

#### 本地推理（`10_推理.py`）
使用本地训练好的策略权重进行实时推理控制：

```bash
python lerobot_example/10_推理.py
```

关键配置项：
- `POLICY_PATH`：策略权重目录
- `REPO_ID`：数据集标识（用于日志）

#### 云端 VLA 推理（`lingbot-vla推理.py`）
通过 WebSocket 连接 LingBot-VLA 推理服务器，使用大模型进行视觉-语言-动作控制。

```bash
python lerobot_example/lingbot-vla推理.py
```

关键配置项：
- `SERVER_HOST` / `SERVER_PORT`：推理服务器地址
- `ROBOT_CONFIG_NAME`：机器人配置名称（对应 `configs/robot_configs/<name>.yaml`）
- `ACTIONS_PER_CHUNK`：每块推理动作数
- `TASK`：自然语言任务指令

**RTC（Real-Time Chunking）参数**（使动作更平滑）：
- `RTC_ENABLED`：总开关，默认 `True`
- `RTC_LOOKAHEAD_RATIO`：自适应触发比例（越大越早触发）
- `RTC_BLEND_STEPS`：chunk 重叠区混合步数
- `RTC_ACTION_EMA_ALPHA`：执行层 EMA 平滑因子（0~1，越小越平滑）
- `RTC_SAFETY_MARGIN_STEPS`：安全余量步数
- `RTC_LATENCY_WINDOW`：推理延迟滑动窗口大小

---

## 全局参数配置

所有入口脚本的硬件参数（串口、ID、摄像头索引等）统一从 [`scripts/Params.py`](scripts/Params.py) 读取。修改该文件即可生效到全部脚本，无需逐个修改。

---

## 注意事项

1. **串口权限**：Linux 下可能需要 `sudo usermod -a -G dialout $USER` 并重新登录。
2. **摄像头占用**：运行前先关闭其他占用摄像头的程序（如微信、Zoom）。
3. **校准后勿动**：执行 `4_机械臂校准标定.py` 后，在校准完成前不要触碰机械臂。
4. **WebSocket 推理**：确保网络稳定，首次连接可能需要 5~10 秒握手时间。
