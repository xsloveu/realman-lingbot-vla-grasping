# YOLO + RealSense + 机械臂运动演示程序
该演示程序通过YOLO识别指定物体，结合RealSense深度相机获取目标位置，将像素坐标转换至机械臂坐标系，控制机械臂移动到目标物体上方。

## 模型选型
程序默认使用 **YOLO-World**：
- **YOLO-World**：适合目标物体频繁变动的场景，直接传入文本提示词（例如`bottle,cup,box`）即可识别，无需重新训练模型。
- **YOLO11**：适合物体类别固定、拥有训练好的`.pt`权重文件的场景。采集自有数据集训练完成后，更适合工程落地使用。

当前默认选用YOLO-World，默认模型路径为`models/yolov8s-worldv2.pt`，CLIP等辅助权重目录为`models/weights`；当物体类别固定、拥有自定义训练模型时，可以切换为YOLO11。

## 安装依赖
```bash
python -m pip install ultralytics
```
程序会优先使用`models/`下的本地模型和权重。

## 带可视化窗口运行
```bash
cd code/client_vla/robot_vision/demo_vis/vis
python yolo_realsense_robot_move.py --classes bottle,cup,box
```
默认只检测、打印坐标，不连接机械臂、不执行运动。

操作焦点需要放在OpenCV图像窗口内：
- `P`：打印当前目标位姿
- `M`：仅在启动时添加`--enable-motion`后，移动机械臂至目标上方
- `Q`：退出程序

允许机械臂运动时启动：
```bash
python yolo_realsense_robot_move.py --classes bottle,cup,box --enable-motion
```

## 无界面·单次自动运动（后台运行）
```bash
cd code/client_vla/robot_vision/demo_vis/vis
python yolo_realsense_robot_move.py --headless --auto-move-once --classes bottle,cup,box --enable-motion
```

## YOLO11模式启动命令
```bash
python yolo_realsense_robot_move.py \
  --backend yolo11 \
  --model yolo11n.pt \
  --classes bottle,cup
```

加载自定义YOLO11模型：
```bash
python yolo_realsense_robot_move.py \
  --backend yolo11 \
  --model /path/to/best.pt \
  --classes your_class_name
```
