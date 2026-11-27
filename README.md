# NBDetect

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.15](https://img.shields.io/badge/PyTorch-2.15-EE4C2C?logo=pytorch&logoColor=white)

This repo is the source code to train and evaluate a real-time nail-biting detection model, including pretrained weights and inference app.

## Quickstart

```bash
python3.12 -m venv .venv   # arm64 Python on Apple silicon, so training runs on the GPU (MPS)
source .venv/bin/activate
pip install -r requirements.txt
```

### Download pretrained checkpoints
```bash
mkdir -p checkpoint
curl -L -o checkpoint/nbdetect_mobilenetv3_224.pt \
  https://huggingface.co/nelikCode/NBDetect/resolve/main/nbdetect_mobilenetv3_224.pt
curl -L -o checkpoint/nbdetect_mobilenetv3_384.pt \
  https://huggingface.co/nelikCode/NBDetect/resolve/main/nbdetect_mobilenetv3_384.pt
curl -L -o checkpoint/nbdetect_mobilenetv3_512.pt \
  https://huggingface.co/nelikCode/NBDetect/resolve/main/nbdetect_mobilenetv3_512.pt
```

### Capture your own data
```
python app.py
```
Open `http://localhost:5009` and start a capture session to populate `dataset/train|val|test`.
The recording plan on that page lists look-alike gestures (vaping, drinking, phone calls...) to record once into train and once into test. Give those sessions a whole-session label so they need no annotating.

### Train the detector
```
python train.py --dataset dataset --output runs/exp01 --epochs 15 --image-size 224
```
Picks CUDA, then MPS (Apple silicon GPU), then CPU. About 30 s per epoch at 224 px on an M-series Mac.

### Evaluate like the app
```
python evaluate_alerts.py runs/exp01/model.pt --split test
```
Replays NailBiteMenu's alert logic per session: false alerts per hour, biting episodes caught, time to alert.

### Export for NailBiteMenu
```
python export_coreml_image.py --checkpoint runs/exp01/model.pt --sizes 224
```

### Serve from an API
```
python inference_server.py
```
Visit `http://localhost:5050/` with an image to get probabilities, or point it at an ONNX file.

### Benchmark latency (optional)
```
python benchmark_latency.py --weights runs/exp01/model.pt
```
Plots land in `plots/` and help compare PyTorch vs. ONNX throughput.

## Optional goodies
- Weights & Biases logging toggles on automatically when `WANDB_API_KEY` is set.
- Add `--export-onnx` during training to keep both `.pt` and `.onnx` for best model.
- `requirements.txt` already includes the extras; comment out `onnxruntime` or `wandb` if you want a slimmer install.
