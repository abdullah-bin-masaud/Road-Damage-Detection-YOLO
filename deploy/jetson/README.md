# Run RoadScan on a Jetson Nano

Tested path: JetPack 4.6 (Ubuntu 18.04, Python 3.6) is too old for current Ultralytics, so use the
ONNX model with TensorRT, or a JetPack 5/6 device (Orin) with Ultralytics directly.

## Option A: JetPack 5/6 (Orin Nano / Xavier)
```bash
git clone https://github.com/abdullah-bin-masaud/Road-Damage-Detection-YOLO.git
cd Road-Damage-Detection-YOLO
pip install ultralytics onnxruntime-gpu
# TensorRT engine (FP16) built on the device itself
yolo export model=models/roadscan-yolo11n-seg.pt format=engine half=True imgsz=512
python scripts/predict.py --source 0 --weights models/roadscan-yolo11n-seg.engine --show
python scripts/export_and_benchmark.py --tag jetson --weights models/roadscan-yolo11n-seg.pt
```

## Option B: original Jetson Nano (JetPack 4.6)
1. On the laptop: `python scripts/export_and_benchmark.py` (creates `models/roadscan-yolo11n-seg.onnx`).
2. Copy the `.onnx` file to the Nano.
3. Build a TensorRT engine on the Nano:
   ```bash
   /usr/src/tensorrt/bin/trtexec --onnx=roadscan-yolo11n-seg.onnx --saveEngine=roadscan.engine --fp16
   ```
   `trtexec` prints the measured latency; record it in `results/benchmark_jetson.json`.

## Camera
A CSI camera (IMX219) works with a GStreamer string as `--source`, or plug in a USB camera and use `--source 0`.
