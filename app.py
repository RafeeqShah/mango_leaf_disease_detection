# Mango Leaf Disease Detection - Gradio app
# Run:  pip install -r requirements.txt   then   python app.py
import json
from pathlib import Path

import gradio as gr
import timm
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.transforms import InterpolationMode

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "models" / "model_config.json").read_text())
CLASS_NAMES = CFG["class_names"]
INTERP = {"bicubic": InterpolationMode.BICUBIC, "bilinear": InterpolationMode.BILINEAR, "nearest": InterpolationMode.NEAREST}


class Net(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        return self.head(self.backbone(x))


def load_model():
    backbone = timm.create_model(CFG["timm_name"], pretrained=False, num_classes=0, **CFG["timm_kwargs"])
    d = CFG["feat_dim"]
    head = nn.Sequential(nn.BatchNorm1d(d), nn.Dropout(0.2), nn.Linear(d, len(CLASS_NAMES)))
    model = Net(backbone, head)
    state = torch.load(ROOT / "models" / "best_model.pt", map_location="cpu")
    state = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
    model.load_state_dict(state)
    return model.eval()


MODEL = load_model()
SIZE = CFG["input_size"][-1]
CROP_PCT = CFG.get("crop_pct") or 0.875
TFM = transforms.Compose([
    transforms.Resize(int(round(SIZE / CROP_PCT)), interpolation=INTERP.get(CFG["interpolation"], InterpolationMode.BICUBIC)),
    transforms.CenterCrop(SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=CFG["mean"], std=CFG["std"]),
])


def predict(image):
    """Return the top-3 diseases with confidence."""
    if image is None:
        return {}
    x = TFM(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(MODEL(x), dim=1)[0]
    top = torch.topk(probs, 3)
    return {CLASS_NAMES[i]: float(p) for p, i in zip(top.values, top.indices)}


EXAMPLES = [str(p) for p in sorted((ROOT / "examples").glob("*")) if p.suffix.lower() in (".jpg", ".jpeg", ".png")]

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a mango leaf image"),
    outputs=gr.Label(num_top_classes=3, label="Top-3 predictions"),
    title="Mango Leaf Disease Detection",
    description="Model: " + CFG["model_name"] + " (" + CFG["strategy"] + "). Upload a clear photo of one mango leaf.",
    examples=EXAMPLES or None,
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()
