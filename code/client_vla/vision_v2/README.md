# V2 YOLO-Attention 视觉端部署包

建议把 V2 放在视觉端电脑运行：视觉端拿到 RealSense 原图后，先用 YOLO 检测积木和夹爪，生成保护 mask；框内保持原图，框外压暗、降饱和、模糊，然后把增强后的图像发给 VLA 推理端。

这样 VLA 推理端仍然保持 V0 模型服务，不需要改权重、不需要重新训练，也方便做 V0/V2 对比。

## 文件说明

```text
config_v2_client.yaml          V2 参数
weights/best.pt                YOLO 权重
yolo_attention_preprocess.py   YOLO-Attention 图像处理核心代码
v2_client_image_enhancer.py    视觉端客户端集成用包装器
test_v2_preprocess_image.py    单张图片离线测试脚本
lingbotvla_realsense_robot_execute_loop_v2.py  V2 实机执行入口
outputs_debug/                 保存原图、YOLO框图、mask、弱化后图
```

## 安装依赖

在视觉端 `ros2_vla` 环境中确认有 ultralytics：

```bash
conda activate ros2_vla
python - <<'PY'
from ultralytics import YOLO
print('ultralytics ok')
PY
```

如果没有，就安装：

```bash
pip install ultralytics
```

## 离线测试

```bash
cd code/client_vla/vision_v2
conda activate ros2_vla
python test_v2_preprocess_image.py \
  --image /path/to/one_camera_image.jpg \
  --v2_config config_v2_client.yaml \
  --output outputs_debug/manual_v2_attention.jpg
```

## 集成到机械臂客户端

在客户端脚本读取相机图像、构造 observation 后，发送给 VLA server 前加入：

```python
from v2_client_image_enhancer import V2ClientImageEnhancer

enhancer = V2ClientImageEnhancer(
    './config_v2_client.yaml',
    image_keys=('observation.images.front',),
)

observation = enhancer.enhance_observation(observation)
```

增强后的调试图会自动保存在 `./outputs_debug`。

## 实机执行入口

```bash
python lingbotvla_realsense_robot_execute_loop_v2.py \
  --host 127.0.0.1 \
  --port 8006 \
  --task "pick up the red block"
```

该入口会把未识别参数转发给 `../robot_runtime/my_code/lingbotvla_realsense_robot_execute_loop_laoshi2.py`，并自动启用 V2 图像增强。

## 对比实验建议

V0：视觉端直接发送原图，连接 VLA 服务端 `8006`。

V2：视觉端先做 YOLO-Attention，再发送增强图，仍可连接同一个 VLA 服务端 `8006`。如果你也保留服务端 V2，可以用 `8007`，但论文实验里更推荐视觉端 V2，因为保存图和排查问题更方便。
