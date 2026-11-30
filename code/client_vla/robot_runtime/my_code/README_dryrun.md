# LingBot-VLA RealSense + RealMan Dry Run

这个目录里的 `lingbotvla_realsense_robot_dryrun.py` 只做推理测试：

- 本地读取 RealSense 彩色图
- 本地读取睿曼机械臂当前状态
- 通过 WebSocket 发给 AutoDL 上的 LingBot-VLA policy server
- 只打印返回的 action
- 不调用任何机械臂运动接口

## 1. AutoDL 启动 policy server

在 AutoDL 上登录：

```bash
ssh -p <SSH_PORT> root@<GPU_SERVER>
```

进入 LingBot-VLA 项目并启动服务：

```bash
conda activate lingbotvla
cd /path/to/lingbot-vla

export QWEN25_PATH=/path/to/Qwen2.5-VL-3B-Instruct

python -m deploy.lingbot_vla_policy \
  --model_path /path/to/posttraining_ckpt/hf_ckpt \
  --norm_path /path/to/your_norm_stats.json \
  --use_length 25 \
  --num_denoising_step 5 \
  --port 8006
```

注意：`--model_path` 需要是 post-training 后的 `hf_ckpt` 目录，里面至少要有：

```text
config.json
*.safetensors
lingbotvla_cli.yaml
```

## 2. 本地建立 SSH 端口转发

本地新开一个终端：

```bash
ssh -N -L 8006:127.0.0.1:8006 -p <SSH_PORT> root@<GPU_SERVER>
```

保持这个终端不要关闭。

## 3. 本地安装轻量依赖

本地客户端建议用 `ros2_venv`，因为这个环境已经有 RealSense 和睿曼 SDK。

```bash
conda activate ros2_venv
python -m pip install websockets msgpack
```

## 4. 先做本地 dry-run，不连 AutoDL

```bash
python code/client_vla/robot_runtime/my_code/lingbotvla_realsense_robot_dryrun.py \
  --dry-run \
  --task "pick up the pen" \
  --count 1
```

这一步只检查本地 RealSense 图像和机械臂状态能不能正常读取。

## 5. 连接 AutoDL，只打印 action，不运动

```bash
python code/client_vla/robot_runtime/my_code/lingbotvla_realsense_robot_dryrun.py \
  --host 127.0.0.1 \
  --port 8006 \
  --robo-name robotwin \
  --task "pick up the pen" \
  --count 3
```

如果你的 AutoDL 服务器使用了新的机器人配置，例如 `configs/robot_configs/realman.yaml`，则把 `--robo-name robotwin` 改成：

```bash
--robo-name realman
```

## 重要说明

当前脚本不会让机械臂运动。它只打印：

- 当前末端 pose
- 当前关节 joint
- 发送给模型的 observation.state
- RealSense 图像 shape
- 模型返回的 action

只有确认 action 维度、单位、含义都和你的 RealMan 机械臂一致后，才能再写执行层。
