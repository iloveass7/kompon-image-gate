# Kapuni — Model 0: Image Gate (Plan & Spec)

**One job:** decide whether an uploaded image is a **building/wall surface** worth sending to
Model A, or something else (road, random object/scene) that should be rejected with a helpful
message. Nothing more. It never scores risk — that stays with Model A.

**Design rule:** minimal, no overlap with Model A, low effort. A "decent enough" gate now;
everything fancier is explicitly future work.

---

## 1. Where it sits in the pipeline

```
User uploads image
      │
      ▼
[ quality pre-check ]  ── fail ──►  "retake: too blurry/dark/small"   (no model, pure heuristic)
      │ pass
      ▼
[ Model 0: Image Gate ]  (3-class classifier)
      │
      ├─ building_surface  ─────►  Model A (crack segmentation + severity)  ── unchanged ──►
      ├─ road_or_pavement  ─────►  reject: "this looks like road/pavement damage"
      └─ other             ─────►  reject: "this doesn't look like a building surface"
```

**Contract (this is what keeps the pipeline intact):**
- Model 0 outputs only **ACCEPT** or **REJECT(reason)**. It never emits a concern/risk tier.
- On ACCEPT, the image is passed to Model A **unchanged** — Model A's output dict is untouched.
- On REJECT, the app shows a message and stops. No risk score is ever produced.

Because the gate only *pre-filters*, it extends the pipeline without changing Model A. Nothing
downstream needs to change.

---

## 2. Classes — 3 (with a binary fallback)

| Class | Action | Why it exists |
|---|---|---|
| `building_surface` | **ACCEPT → Model A** | Walls, columns, beams, slabs, concrete, plaster, masonry — cracked **or** clean. |
| `road_or_pavement` | REJECT (road message) | Road cracks are the #1 look-alike; they deserve their own message. |
| `other` | REJECT (generic message) | Everything else: objects, people, food, scenes, vehicles, textures, screenshots. |

**Important:** `building_surface` includes **clean** walls too. The gate must accept a crack-free
wall and let Model A say "no crack detected." The gate decides *building vs not*, never *crack vs
no-crack* — that's Model A's job, and duplicating it is the overlap we're avoiding.

**Binary fallback (if you want it even smaller):** collapse to `building_surface` vs
`not_building`. You lose the tailored road message but it's one less folder. 3-class is barely more
work (one extra dataset) and gives better UX, so it's the recommended default.

---

## 3. Decision logic (the full contract, incl. safety rule)

```python
TAU = 0.55  # confidence floor; tune after seeing the confusion matrix

def gate(image):
    # 1) cheap quality pre-check — no model
    if not passes_quality(image):          # blur/brightness/resolution heuristic (§5)
        return REJECT("poor_quality",
                      "The image is too unclear. Please retake it in better light, "
                      "closer to the damage, and in focus.")

    cls, conf = classifier(image)          # softmax top class + confidence

    # 2) ACCEPT-ON-UNCERTAINTY (safety rule, mirrors Model A's 'uncertainty escalates')
    #    Wrongly rejecting a REAL dangerous crack is the harmful error. When unsure, pass through.
    if conf < TAU:
        return ACCEPT

    if cls == "building_surface":
        return ACCEPT
    if cls == "road_or_pavement":
        return REJECT("road",
                      "A crack-like pattern was detected, but this appears to be road or "
                      "pavement damage. Kapuni screens building cracks — please upload a wall, "
                      "column, beam, or slab photo.")
    return REJECT("other",
                  "This doesn't appear to be a building surface. Please upload a clear photo of "
                  "a wall, column, beam, slab, or visible building damage.")
```

**Why accept-on-uncertainty and not reject-on-uncertainty:** a false reject of a genuine
dangerous crack means the user gets no screening at all — the worst outcome for a safety tool. A
false accept of junk is cheap: Model A's own no-detection / "Unclear" fail-safe catches it, and the
questionnaire ("is this a wall / column / partition?") is another backstop. So tune for **high
precision on REJECT** — only reject when confident it's non-building.

---

## 4. Datasets — reuse first, download almost nothing

Target ~2,000–3,000 images per class, balanced. "Decent enough," trains in minutes.

| Class | Source | New download? | How much |
|---|---|---|---|
| `building_surface` | **Your existing data:** HRCDS (cracked) + Özgenel *Negative* (clean concrete) + SDNET *walls* (cracked & clean). Add a handful of masonry if easy. | **None** — already on disk | ~2,500, mix cracked + clean |
| `road_or_pavement` | **RDD2022** — sample one or two country subsets (India is South-Asia-relevant) | 1 download (sample, not all) | ~2,500 |
| `other` | **COCO val2017** (~1 GB, 5k imgs) sampled across people/food/objects/scenes; optionally sprinkle a few hundred **DTD** textures for crack-like non-building surfaces | 1 small download | ~2,500 |

Notes:
- The positive class is **free** — it's the data you already downloaded for Model A. This is the
  single biggest effort-saver and it keeps Model 0 consistent with Model A's domain.
- Include **cracked and clean** building images in `building_surface` so the gate doesn't learn
  "building = crack" and wrongly reject clean walls.
- COCO `val2017` alone is enough for `other` — no need for the full COCO, Open Images, ImageNet,
  Places365, ADE20K, RVL-CDIP, RICO, MINC. Those are all future work.

---

## 5. Quality pre-check (no training, ~10 lines)

Runs before the classifier; rejects obviously unusable photos cheaply.

- **Blur:** variance of the Laplacian below a threshold → too blurry.
- **Brightness:** mean luma too low (dark) or too high (overexposed) → reject.
- **Resolution:** shorter side below ~200 px → too small / too far.

This replaces a trained `poor_quality` class (which would overlap Model A's fail-safe and needs
synthetic data that never matches real bad photos). Tune the three thresholds on a few sample
photos.

---

## 6. Model & training (fits your RTX 3060 Ti easily)

- **Model:** MobileNetV3-Small (torchvision, permissive license — **no AGPL**, unlike Model A's
  YOLO). EfficientNet-B0 is a fine alternative.
- **Transfer learning:** ImageNet-pretrained backbone, replace the head with 3 outputs, fine-tune.
- **Config:** img 224, batch 64, ~15 epochs, AdamW lr 5e-4, cosine schedule, AMP. Trains in
  ~10–20 min — the classifier is tiny and the task is visually easy.
- **Augmentation (phone-photo realism):** horizontal flip, mild rotation (±10°), color/brightness
  jitter, occasional blur. (No vertical flip.)
- **Metrics:** accuracy + **per-class recall** + confusion matrix. Watch two numbers:
  `building_surface` **recall** (don't reject real walls) and `road_or_pavement` **precision**
  (when you say "road," be right). Expect >90% accuracy — these three classes are visually
  distinct, so this is a low-risk, high-success model.

---

## 7. Integration with Model A (one wrapper)

```python
def run_kapuni(image):
    decision = gate(image)                 # Model 0
    if decision.action == "REJECT":
        return {"stage": "gate", "rejected": True,
                "reason": decision.reason, "message": decision.message}
    # ACCEPT -> Model A, unchanged
    result = model_a.predict(image)         # analyze() + severity_from_detections()
    return {"stage": "model_a", "rejected": False, **result}
```

The gate is a new module (`gate.py`) that runs first; Model A's `analyze()` /
`severity_from_detections()` stay exactly as built. In Streamlit, load both models once at startup.

---

## 8. What we deliberately cut (say this as "future work")

Listed as *considered*, not built — good report material:
- Separate `vehicle_damage` class (CarDD), `document`/`screenshot` classes (RVL-CDIP, RICO).
- `non_building_material_texture` / material classes (DTD, MINC).
- Scene-context reasoning (Places365, ADE20K) and broader object rejection (Open Images,
  ImageNet).
- A trained (vs heuristic) quality model with real bad-photo examples.

Framing: *"Model 0 ships as a lightweight 3-class gate; the taxonomy is designed to extend to
vehicle, document, screenshot, and material classes as labelled data is added."*

---

## 9. Limitations & safety (for the Model Card)

- Coarse domain filter, **not** a content-verification system. Positives are concrete-biased, so a
  brick/plaster wall could occasionally land in `other`; **accept-on-uncertainty** mitigates this,
  and it's flagged as a known gap (same concrete-vs-masonry theme as Model A).
- Never rejects on low confidence — favours letting a possibly-real crack through over blocking it.
- Emits no risk verdict; all safety wording stays in Model A.

## 10. Licenses to log

- MobileNetV3 / torchvision weights — BSD-style (permissive).
- RDD2022 — check repo terms; COCO — CC BY 4.0; DTD — research use; plus your existing
  building/crack dataset licenses already logged for Model A.

---

## 11. Build checklist (each step small)

1. `build_gate_dataset.py` — assemble 3 folders: sample your existing building data (positive),
   sample RDD2022 (road), sample COCO val2017 (+optional DTD) (other). Balance to ~2.5k each.
   *(~30 min, mostly downloads.)*
2. `train_gate.py` — MobileNetV3-Small, 15 epochs. *(~15 min on your GPU.)*
3. `gate.py` — quality heuristic + classifier + the decision contract (§3), import-ready.
4. Wire `run_kapuni()` (§7) in the app so the gate runs before Model A.
5. Check the confusion matrix; tune `TAU` and the 3 quality thresholds. *(~20 min.)*

Total hands-on time: an afternoon, most of it downloads and training you don't babysit.
