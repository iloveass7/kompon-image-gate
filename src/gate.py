"""
gate.py  —  Kapuni Model 0 inference + decision contract
Quality pre-check + 3-class gate + accept-on-uncertainty. Import-ready for Streamlit.

CLI:
    python gate.py --image photo.jpg
"""
import argparse, json
import numpy as np
from PIL import Image
import torch, torch.nn as nn
from torchvision import transforms, models

# --- tunables ---
TAU = 0.55            # confidence floor; below this -> ACCEPT (accept-on-uncertainty)
BLUR_MIN = 60.0       # variance-of-Laplacian below this -> too blurry
BRIGHT_LO, BRIGHT_HI = 40, 215   # mean luma bounds (0-255)
MIN_SIDE = 200        # shorter side in pixels

_model, _cfg, _tf = None, None, None


def _load(weights="models/gate_mobilenetv3.pth", cfg="models/gate_config.json"):
    global _model, _cfg, _tf
    if _model is not None:
        return
    _cfg = json.load(open(cfg))
    m = models.mobilenet_v3_small(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, len(_cfg["classes"]))
    m.load_state_dict(torch.load(weights, map_location="cpu"))
    m.eval()
    _model = m
    _tf = transforms.Compose([
        transforms.Resize((_cfg["img_size"], _cfg["img_size"])),
        transforms.ToTensor(), transforms.Normalize(_cfg["mean"], _cfg["std"]),
    ])


def passes_quality(pil_img):
    """Cheap blur/brightness/resolution check. Returns (ok: bool, reason: str)."""
    g = np.asarray(pil_img.convert("L"), dtype=np.float32)
    h, w = g.shape
    if min(h, w) < MIN_SIDE:
        return False, "too_small"
    mean_luma = g.mean()
    if mean_luma < BRIGHT_LO:
        return False, "too_dark"
    if mean_luma > BRIGHT_HI:
        return False, "overexposed"
    # variance of Laplacian (manual 3x3, no cv2 dependency)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    if lap.var() < BLUR_MIN:
        return False, "too_blurry"
    return True, "ok"


def gate(pil_img):
    """Returns dict: {action: 'ACCEPT'|'REJECT', reason, message, class?, conf?}."""
    ok, why = passes_quality(pil_img)
    if not ok:
        return {"action": "REJECT", "reason": why,
                "message": "The image is too unclear. Please retake it in better light, "
                           "closer to the damage, and in focus."}
    _load()
    with torch.no_grad():
        logits = _model(_tf(pil_img.convert("RGB")).unsqueeze(0))
        prob = torch.softmax(logits, 1)[0].numpy()
    idx = int(prob.argmax()); conf = float(prob[idx]); cls = _cfg["classes"][idx]

    # accept-on-uncertainty: never block a possibly-real crack
    if conf < TAU or cls == "building_surface":
        return {"action": "ACCEPT", "class": cls, "conf": conf}
    if cls == "road_or_pavement":
        return {"action": "REJECT", "reason": "road", "class": cls, "conf": conf,
                "message": "A crack-like pattern was detected, but this appears to be road or "
                           "pavement damage. Kapuni screens building cracks — please upload a "
                           "wall, column, beam, or slab photo."}
    return {"action": "REJECT", "reason": "other", "class": cls, "conf": conf,
            "message": "This doesn't appear to be a building surface. Please upload a clear photo "
                       "of a wall, column, beam, slab, or visible building damage."}


def run_kapuni(pil_img, model_a_predict=None):
    """Full path: gate -> (if accepted) Model A. Pass Model A's predict fn to enable it."""
    d = gate(pil_img)
    if d["action"] == "REJECT":
        return {"stage": "gate", "rejected": True, "reason": d["reason"], "message": d["message"]}
    if model_a_predict is None:
        return {"stage": "gate", "rejected": False, "message": "accepted -> hand to Model A"}
    return {"stage": "model_a", "rejected": False, **model_a_predict(pil_img)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    args = ap.parse_args()
    d = gate(Image.open(args.image))
    print(d)


if __name__ == "__main__":
    main()
