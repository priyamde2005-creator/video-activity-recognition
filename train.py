"""Train the CNN+LSTM classifier.

Usage (Colab/GPU recommended):
    python train.py --data UCF-101 --num_classes 10 --epochs 10
Dataset layout: UCF-101/<ClassName>/<video>.avi
"""
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from data import VideoFolder
from model import CNNLSTM

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--num_classes", type=int, default=10)  # use first N classes for speed
p.add_argument("--frames", type=int, default=16)
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--out", default="checkpoint.pt")
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
import os
all_classes = sorted(d for d in os.listdir(a.data) if os.path.isdir(os.path.join(a.data, d)))
classes = all_classes[: a.num_classes]
ds = VideoFolder(a.data, classes, a.frames)
n_val = max(1, int(0.2 * len(ds)))
tr, va = random_split(ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(42))
tl = DataLoader(tr, a.batch, shuffle=True, num_workers=2)
vl = DataLoader(va, a.batch, num_workers=2)

model = CNNLSTM(len(classes)).to(dev)
for p_ in model.cnn.parameters():   # freeze CNN, train LSTM + head (fast, works on small data)
    p_.requires_grad = False
opt = torch.optim.Adam([p_ for p_ in model.parameters() if p_.requires_grad], lr=a.lr)
loss_fn = nn.CrossEntropyLoss()

best = 0.0
for ep in range(a.epochs):
    model.train()
    for x, y in tl:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    model.eval()
    correct = 0
    with torch.no_grad():
        for x, y in vl:
            correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
    acc = correct / len(va)
    print(f"epoch {ep + 1}/{a.epochs}  val_acc={acc:.3f}")
    if acc >= best:
        best = acc
        torch.save({"state": model.state_dict(), "classes": classes, "frames": a.frames}, a.out)
print(f"best val acc {best:.3f} -> saved {a.out}")
