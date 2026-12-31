# Handshape Module (`V7 Skeletal Hand-ResNet` + `V3 Heuristics`)

Standalone HamNoSys Handshape recognition module (completely independent of Palm Orientation).

## Folder Structure

```text
handshape/
├── README.md
├── requirements.txt
├── predict_handshape_v7.py          # V7 128-D Skeletal Hand-ResNet + geometric modifiers (76.9% DGS)
├── Handshape_Model.py               # V3 Heuristic Handshape classifier (NODE_A, NODE_C, NODE_D, NODE_E)
└── weights/
    ├── v7_dgs_handshape_resnet.pth  # Trained V7 Hand-ResNet weights (1.79 MB)
    ├── v7_encoders.json             # 12-class HamNoSys handshape encoder
    └── hand_landmarker.task         # MediaPipe hand landmark model (7.46 MB)
```

## Quickstart Execution

```bash
pip install -r handshape/requirements.txt

# V7 Neural Hand-ResNet + Geometric Modifiers (recommended)
python handshape/predict_handshape_v7.py path/to/video.mp4
```

### Python Integration

```python
from handshape.predict_handshape_v7 import HandshapeV7Predictor

predictor = HandshapeV7Predictor()
result = predictor.predict_video("path/to/video.mp4")
# result -> {"handshape": "hamflathand", "modifiers": ["hamthumboutmod"], "confidence": 0.91, "top3": [...]}
```
