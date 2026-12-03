#!/usr/bin/env python3
"""Training curves for the presentation: frozen ResNet-18 features + linear head vs full fine-tuning.

    python3 ml/training_curves.py <merged dataset> --out curves.json

Same split for both (splits.csv: whole bursts in train / val, so validation bursts are never seen in
training). Binary task: hazard vs normal. Logs per epoch: train loss, train accuracy, val loss, val
accuracy, wall time.
  head      : the deployed head re-implemented in PyTorch (standardised 1,024 features, one linear layer,
              class-weighted cross-entropy, L2 weight decay); features cached from ml/loso_eval.py
  finetune  : all 11 M ResNet-18 weights trained on the colour photos (ImageNet start, Adam 3e-4, flips)
"""
import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def bce_acc(logits, y, w):
    loss = nn.functional.cross_entropy(logits, y, weight=w)
    return float(loss), float((logits.argmax(1) == y).float().mean())


def head(ds, tr, va, ytr, yva, epochs=150):
    F = np.load(os.path.join(ds, 'results', 'features.npz'))
    X = np.hstack([F['rgb'], F['hha']]).astype(np.float32)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xt, Xv = torch.tensor((X[tr] - mu) / sd), torch.tensor((X[va] - mu) / sd)
    yt, yv = torch.tensor(ytr), torch.tensor(yva)
    w = torch.tensor(len(ytr) / (2 * np.bincount(ytr)), dtype=torch.float32)
    torch.manual_seed(0)
    m = nn.Linear(1024, 2)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-2)
    log, t0 = [], time.time()
    for ep in range(1, epochs + 1):
        m.train()
        for idx in torch.randperm(len(yt)).split(128):
            opt.zero_grad()
            nn.functional.cross_entropy(m(Xt[idx]), yt[idx], weight=w).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            tl, ta = bce_acc(m(Xt), yt, w)
            vl, vacc = bce_acc(m(Xv), yv, w)
        log.append({'epoch': ep, 'train_loss': tl, 'train_acc': ta, 'val_loss': vl, 'val_acc': vacc, 'time_s': time.time() - t0})
    return log


def finetune(ds, rows, tr, va, ytr, yva, epochs, dev):
    import torchvision

    def load(ix):
        out = []
        for i in ix:
            im = cv2.cvtColor(cv2.imread(os.path.join(ds, rows[i]['file_rgb'])), cv2.COLOR_BGR2RGB)
            out.append(((cv2.resize(im, (224, 224)).astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))
        return torch.tensor(np.stack(out))
    t_load = time.time()
    Xt, Xv = load(np.nonzero(tr)[0]), load(np.nonzero(va)[0])
    print(f'loaded {len(Xt)} + {len(Xv)} photos in {time.time() - t_load:.0f} s', flush=True)
    yt, yv = torch.tensor(ytr), torch.tensor(yva)
    w = torch.tensor(len(ytr) / (2 * np.bincount(ytr)), dtype=torch.float32).to(dev)
    torch.manual_seed(0)
    m = torchvision.models.resnet18(weights='DEFAULT')
    m.fc = nn.Linear(512, 2)
    m = m.to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=3e-4)

    def evaluate(X, y):
        m.eval()
        L, A, n = 0.0, 0.0, 0
        with torch.no_grad():
            for i in range(0, len(X), 128):
                lo = m(X[i:i + 128].to(dev))
                yy = y[i:i + 128].to(dev)
                L += float(nn.functional.cross_entropy(lo, yy, weight=w, reduction='sum'))
                A += float((lo.argmax(1) == yy).sum())
                n += len(yy)
        return L / n, A / n
    log, t0 = [], time.time()
    for ep in range(1, epochs + 1):
        m.train()
        for idx in torch.randperm(len(yt)).split(32):
            x = Xt[idx]
            if np.random.rand() < 0.5:
                x = torch.flip(x, [3])
            opt.zero_grad()
            nn.functional.cross_entropy(m(x.to(dev)), yt[idx].to(dev), weight=w).backward()
            opt.step()
        tl, ta = evaluate(Xt, yt)
        vl, vacc = evaluate(Xv, yv)
        log.append({'epoch': ep, 'train_loss': tl, 'train_acc': ta, 'val_loss': vl, 'val_acc': vacc, 'time_s': time.time() - t0})
        print(f'finetune epoch {ep}: train loss {tl:.3f} acc {ta:.3f} | val loss {vl:.3f} acc {vacc:.3f} | {time.time() - t0:.0f} s', flush=True)
    return log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--out', default='curves.json')
    ap.add_argument('--epochs', type=int, default=8)
    a = ap.parse_args()
    try:
        import certifi
        os.environ.setdefault('SSL_CERT_FILE', certifi.where())
    except ImportError:
        pass
    rows = list(csv.DictReader(open(os.path.join(a.dataset, 'splits.csv'))))
    y = np.array([0 if r['scene'] == 'normal' else 1 for r in rows])
    sp = np.array([r['split'] for r in rows])
    tr, va = sp == 'train', np.isin(sp, ['val', 'test'])           # validate on every burst not in train
    print(f'train {tr.sum()} frames ({len({r["session"] + r["checkpoint"] for r, t in zip(rows, tr) if t})} bursts), '
          f'val {va.sum()} frames', flush=True)
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    out = {'head': head(a.dataset, tr, va, y[tr], y[va]),
           'finetune': finetune(a.dataset, rows, tr, va, y[tr], y[va], a.epochs, dev),
           'n_train': int(tr.sum()), 'n_val': int(va.sum()), 'device': dev}
    json.dump(out, open(a.out, 'w'))
    h = out['head'][-1]
    print(f"head: {h['time_s']:.1f} s for 150 epochs, val acc {h['val_acc']:.3f}")


if __name__ == '__main__':
    main()
