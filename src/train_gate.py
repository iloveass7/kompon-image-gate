"""
train_gate.py  —  Kapuni Model 0
Train a 3-class image gate (MobileNetV3-Small, torchvision).

Usage:
    python train_gate.py --data gate_dataset
Outputs: models/gate_mobilenetv3.pth  +  models/gate_config.json
"""
import argparse, json
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import confusion_matrix, classification_report

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def loaders(root, batch):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(0.3, 0.3, 0.3, 0.05),
        transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    tr = datasets.ImageFolder(f"{root}/train", train_tf)
    va = datasets.ImageFolder(f"{root}/val", eval_tf)
    return (DataLoader(tr, batch, shuffle=True, num_workers=4, pin_memory=True),
            DataLoader(va, batch, shuffle=False, num_workers=4, pin_memory=True),
            tr.classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="gate_dataset")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, classes = loaders(args.data, args.batch)
    print("classes:", classes, "| device:", dev)

    model = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(classes))
    model = model.to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    crit = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(dev == "cuda"))

    best_acc = -1.0
    for ep in range(1, args.epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=(dev == "cuda")):
                loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        sched.step()

        model.eval(); preds, gts = [], []
        with torch.no_grad():
            for x, y in val_loader:
                out = model(x.to(dev)).argmax(1).cpu().numpy()
                preds.extend(out); gts.extend(y.numpy())
        acc = float(np.mean(np.array(preds) == np.array(gts)))
        tag = ""
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "models/gate_mobilenetv3.pth")
            json.dump({"classes": classes, "img_size": IMG_SIZE, "mean": MEAN, "std": STD},
                      open("models/gate_config.json", "w"), indent=2)
            tag = "  <- saved"
        print(f"epoch {ep}/{args.epochs}  val_acc={acc:.4f}{tag}")

    # final report on best
    model.load_state_dict(torch.load("models/gate_mobilenetv3.pth"))
    model.eval(); preds, gts = [], []
    with torch.no_grad():
        for x, y in val_loader:
            preds.extend(model(x.to(dev)).argmax(1).cpu().numpy()); gts.extend(y.numpy())
    print("\nconfusion matrix [rows=true, cols=pred], order =", classes)
    print(confusion_matrix(gts, preds))
    print("\n", classification_report(gts, preds, target_names=classes, digits=4))
    print("best val acc:", round(best_acc, 4))
    print("saved: models/gate_mobilenetv3.pth, models/gate_config.json")


if __name__ == "__main__":
    main()
