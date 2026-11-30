# Run RoadScan on a Raspberry Pi 4B

The Pi has no GPU, so use the ONNX model with ONNX Runtime (faster than PyTorch on ARM CPUs).

```bash
sudo apt install -y python3-venv python3-opencv
python3 -m venv .venv && source .venv/bin/activate
pip install ultralytics onnxruntime
git clone https://github.com/abdullah-bin-masaud/Road-Damage-Detection-YOLO.git
cd Road-Damage-Detection-YOLO
# copy models/roadscan-yolo11n-seg.onnx from the laptop (or export it here)
python scripts/export_and_benchmark.py --tag raspberry-pi-4b --imgsz 320
python scripts/predict.py --source 0 --weights models/roadscan-yolo11n-seg.onnx --show
```

Tips for speed on the Pi: use `--imgsz 320`, a 64-bit OS, and process every 2nd frame for a dash-cam style
use case (potholes don't move, so 5 FPS is enough at city speeds).
