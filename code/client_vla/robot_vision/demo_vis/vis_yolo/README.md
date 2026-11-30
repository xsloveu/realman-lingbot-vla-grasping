# RealSense YOLO Detection Test

默认模型：

```text
./best.pt
```

实时预览：

```bash
cd code/client_vla/robot_vision/demo_vis/vis_yolo
conda activate ros2_vla

python ./realsense_yolo_detect.py \
  --conf 0.25 \
  --fps 30
```

无窗口运行，同时保存检测图和 CSV：

```bash
python ./realsense_yolo_detect.py \
  --no-window \
  --count 300 \
  --conf 0.25 \
  --save-dir ./runs/test_best \
  --save-every 10 \
  --csv ./runs/test_best/detections.csv
```

输出说明：

- 预览窗口绿色框：YOLO 检测框。
- `z=...m`：检测框中心附近的 RealSense 深度中位数。
- CSV：每个检测框的类别、置信度、像素框、中心点和深度。

如果要算严格 accuracy/mAP，需要另外准备带标注的验证集；实时相机只能看检测稳定性、漏检、误检和深度是否合理。
