import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

GLARED = Path("images/glared")
CLEAN = Path("images/clean")
BOOFCV = Path("images/boofcv_cropped/glare")   # no clean images, so test only
CKPT = Path("checkpoints/glare_unet_best.pt")
OUT = Path("images/glare_unet")
SIZE, EPOCHS, BATCH = 256, 20, 16
device = "cuda" if torch.cuda.is_available() else "cpu"   # (mps crashes on ConvTranspose2d)

# ---- Load data (kept in memory as uint8) ----
paths = sorted(GLARED.glob("qr_*/*/v*/*.png"))
qr_ids = sorted({p.relative_to(GLARED).parts[0] for p in paths})


def read(path, gray=False):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    return cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


clean = {q: read(CLEAN / q / f"{q}.png", True) < 128 for q in qr_ids}  # True = dark

# ---- 80/10/10 split by QR id ----
random.seed(0)
random.shuffle(qr_ids)
n = len(qr_ids)
train_ids = set(qr_ids[: int(0.8 * n)])
val_ids = set(qr_ids[int(0.8 * n): int(0.9 * n)])


def qr_of(p):
    return p.relative_to(GLARED).parts[0]


def make(selected):
    X = torch.tensor(np.stack([read(p)[..., ::-1] for p in selected]))
    X = X.permute(0, 3, 1, 2).contiguous()                        # N,3,H,W uint8
    Y = torch.tensor(np.stack([clean[qr_of(p)] for p in selected]))
    return X, Y[:, None].float()


train_paths = [p for p in paths if qr_of(p) in train_ids]
val_paths = [p for p in paths if qr_of(p) in val_ids]
test_paths = [p for p in paths if qr_of(p) not in train_ids | val_ids]
print(f"train: {len(train_paths)}  val: {len(val_paths)}  test: {len(test_paths)}")


# ---- Small U-Net ----
def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1, self.e2, self.mid = block(3, 16), block(16, 32), block(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.u2, self.d2 = nn.ConvTranspose2d(64, 32, 2, 2), block(64, 32)
        self.u1, self.d1 = nn.ConvTranspose2d(32, 16, 2, 2), block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        m = self.mid(self.pool(e2))
        d2 = self.d2(torch.cat([self.u2(m), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)  # logits


model = UNet().to(device)
loss_fn = nn.BCEWithLogitsLoss()


def val_loss(X, Y):
    model.eval()
    total = 0
    with torch.no_grad():
        for i in range(0, len(X), BATCH):
            x, y = X[i:i + BATCH].to(device).float() / 255, Y[i:i + BATCH].to(device)
            total += loss_fn(model(x), y).item() * len(x)
    return total / len(X)


# ---- Train (saves the checkpoint with the lowest validation loss) ----
if "--test-only" not in sys.argv:
    Xtr, Ytr = make(train_paths)
    Xva, Yva = make(val_paths)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr))
        total = 0
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            x, y = Xtr[idx].to(device).float() / 255, Ytr[idx].to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)

        v = val_loss(Xva, Yva)
        note = ""
        if v < best:
            best = v
            torch.save(model.state_dict(), CKPT)
            note = "  <- saved"
        print(f"epoch {epoch + 1}/{EPOCHS}  train {total / len(Xtr):.4f}  val {v:.4f}{note}")

# ---- Load the best checkpoint ----
model.load_state_dict(torch.load(CKPT, map_location=device))
model.eval()


def predict(x):  # uint8 N,3,H,W -> bool N,H,W (True = dark module)
    with torch.no_grad():
        return (model(x.to(device).float() / 255) > 0)[:, 0].cpu().numpy()


def save(path, pred):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.where(pred, 0, 255).astype(np.uint8))


# ---- Test on held-out synthetic QRs ----
Xte, Yte = make(test_paths)
correct = 0
for i in range(0, len(Xte), BATCH):
    pred = predict(Xte[i:i + BATCH])
    correct += (pred == (Yte[i:i + BATCH, 0].numpy() > 0.5)).sum()
    for j, p in enumerate(test_paths[i:i + BATCH]):
        save(OUT / "synthetic" / p.relative_to(GLARED), pred[j])
print(f"Test pixel accuracy: {correct / Yte.numel():.4f}")

# ---- Run on BoofCV (no clean images, so just save outputs to look at) ----
for p in sorted(BOOFCV.glob("*_qr*.png")):
    x = torch.tensor(read(p)[..., ::-1].copy()).permute(2, 0, 1)[None]
    save(OUT / "boofcv" / p.relative_to(BOOFCV), predict(x)[0])
print(f"Saved predictions under {OUT}")