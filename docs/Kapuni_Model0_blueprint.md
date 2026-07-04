# Kapuni — Model 0: Image Gate (Build Blueprint)

**Job:** decide if an upload is a **building surface** (→ Model A) or **not** (→ reject with a
message). Runs before Model A. Emits only ACCEPT / REJECT — never a risk score.

**Status:** ready to build. Scripts written and syntax-checked: `build_gate_dataset.py`,
`train_gate.py`, `gate.py`.

---

## 1. Pipeline position

```
upload → quality pre-check → Model 0 gate → building_surface → Model A → severity dict
                  │                        ├ road_or_pavement → reject (road msg)
                  └ fail → reject (retake)  └ other            → reject (generic msg)
```

Contract: on ACCEPT the image goes to Model A **unchanged**; on REJECT the app shows a message and
stops. Nothing about Model A's output changes.

---

## 2. Classes (3)

| Class | Action | Source data |
|---|---|---|
| `building_surface` | ACCEPT → Model A | **HRCDS** (same images Model A trained on) |
| `road_or_pavement` | REJECT (road message) | **RDD2022** (India subset) |
| `other` | REJECT (generic message) | **COCO val2017** |

Decision made: `building_surface` uses **HRCDS alone** — Özgenel/SDNET were not downloaded and are
not needed for a working gate. Noted limitation below.

---

## 3. Datasets — where they came from

| Class | Dataset | Link | Notes |
|---|---|---|---|
| building_surface | HRCDS | already on disk (Model A's training images) | ~1,800 images; all **damaged** surfaces |
| road_or_pavement | RDD2022 | https://doi.org/10.6084/m9.figshare.21431547.v1 | use `India/train/images`; dashcam road shots = strong hard-negative |
| other | COCO val2017 | http://images.cocodataset.org/zips/val2017.zip | ~5,000 images, broad objects/scenes; images only, no annotations |

Balance to the smallest class (~1,800) via `--per-class 1800`.

---

## 4. Known limitation: no clean-surface examples

HRCDS is entirely **damaged** walls, so `building_surface` has no clean-wall examples. Risk: the
gate could learn "building = damage" and push a very clean wall toward `other`.

**Mitigation (already in `gate.py`):** accept-on-uncertainty. Below the confidence floor `TAU`,
the gate ACCEPTS and lets Model A make the call. A clean wall that lands as low-confidence
`other`/`building_surface` still gets through, and Model A reports "no damage."

**Future work:** add clean building/wall images (Özgenel Negative, SDNET) to `building_surface`.

---

## 5. Decision logic (in `gate.py`)

```
quality pre-check (blur / brightness / resolution)  ── fail ──► REJECT("poor_quality")
classifier → (class, conf)
if conf < TAU:                         ACCEPT      # accept-on-uncertainty (safety rule)
elif class == building_surface:        ACCEPT
elif class == road_or_pavement:        REJECT("road")
else:                                  REJECT("other")
```

- `TAU = 0.55` (tune after seeing the confusion matrix).
- Safety direction: wrongly rejecting a real crack photo is the harmful error, so **accept when
  unsure**; only reject on confident non-building. Rejects are recoverable (user re-uploads).
- Quality pre-check is a heuristic (variance-of-Laplacian blur, mean-luma brightness, min side),
  not a trained class. Thresholds at the top of `gate.py`: `BLUR_MIN`, `BRIGHT_LO/HI`, `MIN_SIDE`.

---

## 6. Model & training

- **Model:** MobileNetV3-Small (torchvision, permissive license — no AGPL).
- **Transfer learning** from ImageNet weights; head swapped to 3 classes.
- **Config:** img 224, batch 64, ~15 epochs, AdamW lr 5e-4, cosine, AMP. Trains in ~10–20 min on
  the RTX 3060 Ti. This is a visually easy task — expect >90% accuracy.
- **Augmentation:** flip, mild rotation (±10°), colour/brightness jitter, occasional blur.
- **Outputs:** `gate_mobilenetv3.pth` + `gate_config.json` (classes, img size, normalisation).
- **Metrics to read:** accuracy + **per-class recall** + confusion matrix. Watch `building_surface`
  recall (don't reject real walls) and `road_or_pavement` precision (when you say road, be right).

---

## 7. Integration (`run_kapuni` in `gate.py`)

```python
d = gate(image)                       # Model 0
if d["action"] == "REJECT":
    show(d["message"]); stop
else:
    result = model_a.predict(image)   # Model A, unchanged
```

Load both models once at app startup. `analyze()` / `severity_from_detections()` from Model A's
`predict.py` stay exactly as they are.

---

## 8. Build steps

1. Confirm three folder paths exist and hold `.jpg`s: HRCDS images, RDD2022 `India/train/images`,
   COCO `val2017`. (Verify `val2017` is COCO val2017, not another file.)
2. Build:
   ```
   python build_gate_dataset.py \
     --building /path/HRCDS/images \
     --road     /path/RDD2022/India/train/images \
     --other    /path/val2017 \
     --per-class 1800 --output gate_dataset
   ```
3. Check printed counts are balanced (~1,800 each).
4. Train: `python train_gate.py --data gate_dataset`
5. Read confusion matrix; confirm `building_surface` recall is high.
6. Test: `python gate.py --image some_photo.jpg`
7. Tune `TAU` and the quality thresholds in `gate.py` if needed.
8. Wire `run_kapuni()` into the app.

---

## 9. Licenses to log

- MobileNetV3 / torchvision weights — BSD-style (permissive).
- HRCDS — as logged for Model A.
- RDD2022 — Open Data (Figshare, CC); confirm on the page.
- COCO — CC BY 4.0 (images).

---

## 10. Report framing

- Model 0 ships as a lightweight 3-class gate with a quality pre-check and accept-on-uncertainty.
- Taxonomy is designed to extend (vehicle, document, screenshot, material classes) as labelled data
  is added — stated as future work.
- Limitation: `building_surface` trained on damaged concrete only (no clean or masonry surfaces);
  mitigated by accept-on-uncertainty and the downstream Model A / questionnaire.
