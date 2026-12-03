#!/usr/bin/env python3
"""WHERE does a checkpoint differ from normal? SPADE anomaly map for the dashboard: the decision still comes
from ml/predict.py (classifier + anomaly score); this only shows where the scene differs.

Method: SPADE, Cohen & Hoshen, "Sub-Image Anomaly Detection with Deep Pyramid Correspondences",
arXiv:2005.02357, 2020 (also the basis of PatchCore, Roth et al., CVPR 2022):
  1. image-level kNN: retrieve the K = 10 normal (clear) training images closest to the test image in the
     global feature space (here: the same RGB + HHA ResNet-18 feature as the anomaly score);
  2. pyramid correspondence: every location of the test image gets the distance to its nearest location in
     those K images, using a feature pyramid (ResNet-18 layer2 + layer3, as in the paper);
  3. the map is upsampled and smoothed with a Gaussian (sigma = 4 px).
Our adaptations: both the colour image and the HHA depth image (Gupta et al., ECCV 2014) are used and their
maps averaged (RGB-D); features are pooled to a 10 x 10 grid; every 2nd clear frame is kept as reference.

    python3 ml/where.py build <dataset>                  # once: results/patch_bank.npz from the clear frames
    python3 ml/where.py show <dataset> <burst folder>    # contact sheet of heat maps (check)

Nearest location may be anywhere in the reference images, so small viewpoint changes do not matter. The map is divided by the 99th percentile of the same map on clear frames
("normal level"). The box marks the hottest region of the frame (> 0.8 x its peak and > 0.7); the dashboard
draws it only when the hazard model's decision is HAZARD.
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ground import fit_floor_constrained, hha  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
G = 10
K = 10


class Net:
    def __init__(self):
        try:
            import certifi
            os.environ.setdefault('SSL_CERT_FILE', certifi.where())
        except ImportError:
            pass
        import torch
        import torchvision
        self.torch = torch
        m = torchvision.models.resnet18(weights='DEFAULT').eval()
        self.dev = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
        self.body = torch.nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3).to(self.dev)
        self.tail = torch.nn.Sequential(m.layer4, m.avgpool).to(self.dev)

    def __call__(self, imgs):
        """list of HxWx3 RGB uint8 -> (pyramid patch features N x G*G x 384, global N x 512)"""
        t = self.torch
        x = np.stack([((cv2.resize(i, (224, 224)).astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1) for i in imgs])
        with t.no_grad():
            f2 = self.body[:-1](t.from_numpy(x).to(self.dev))          # layer2: 128 x 28 x 28
            f3 = self.body[-1](f2)                                      # layer3: 256 x 14 x 14
            g = self.tail(f3).flatten(1)
            pool = t.nn.functional.adaptive_avg_pool2d
            levels = []
            for f in (f2.cpu(), f3.cpu()):                             # (MPS cannot pool 28 -> 10)
                q = pool(f, G).flatten(2).transpose(1, 2)
                levels.append(q / (q.norm(dim=2, keepdim=True) + 1e-6))
            p = t.cat(levels, 2) / np.sqrt(2)                          # pyramid, unit length
        return p.cpu().numpy().astype(np.float32), g.cpu().numpy()


def views(rgb, depth):
    return rgb, hha(depth, fit_floor_constrained(depth))


def frame_feats(net, rgb, depth):
    a, b = views(rgb, depth)
    p, g = net([a, b])
    glob_ = np.concatenate([g[0], g[1]])
    return p, glob_ / np.linalg.norm(glob_)


def raw_map(p, gq, bank, exclude=None, k=K):
    ok = np.ones(len(bank['glob']), bool) if exclude is None else bank['scene'] != exclude
    sims = bank['glob'][ok] @ gq
    nn = np.nonzero(ok)[0][np.argsort(-sims)[:k]]
    out = []
    for v in range(2):                                     # colour, HHA
        ref = bank['patch'][nn, v].reshape(-1, p.shape[2]).astype(np.float32)   # (k*G*G, 384)
        d = 1 - (p[v] @ ref.T).max(1)                      # G*G
        out.append(d.reshape(G, G))
    return (out[0] + out[1]) / 2


def build(dataset):
    rows = list(csv.DictReader(open(os.path.join(dataset, 'splits.csv'))))
    clear = [i for i, r in enumerate(rows) if r['scene'] == 'normal'][::2]     # every 2nd clear frame
    net = Net()
    P, Gl, S = [], [], []
    for n, i in enumerate(clear):
        r = rows[i]
        rgb = cv2.cvtColor(cv2.imread(os.path.join(dataset, r['file_rgb'])), cv2.COLOR_BGR2RGB)
        d = cv2.imread(os.path.join(dataset, r['file_depth']), cv2.IMREAD_UNCHANGED)
        p, g = frame_feats(net, rgb, d)
        P.append(p.astype(np.float16))
        Gl.append(g)
        S.append(f'{r["session"]}|{r["checkpoint"]}|{r["hazard"]}')
        if n % 200 == 0:
            print(f'  {n}/{len(clear)}', flush=True)
    bank = {'patch': np.stack(P), 'glob': np.stack(Gl).astype(np.float32), 'scene': np.array(S)}
    # normal level: maps of clear frames against the OTHER scenes, 99th percentile of all cells
    rng = np.random.default_rng(0)
    vals = []
    for i in rng.choice(len(S), min(300, len(S)), replace=False):
        vals.append(raw_map(bank['patch'][i].astype(np.float32), bank['glob'][i], bank, exclude=S[i]).ravel())
    bank['normal_level'] = np.float32(np.percentile(np.concatenate(vals), 99))
    out = os.path.join(dataset, 'results', 'patch_bank.npz')
    np.savez_compressed(out, **bank)
    print(f'{len(S)} clear frames, normal level {bank["normal_level"]:.4f} -> {out}')


def load_bank(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def localize(net, bank, rgb, depth, exclude=None):
    """-> heat (H x W, 1 = normal level), box (x0, y0, x1, y1) in RGB pixels or None, peak value"""
    p, g = frame_feats(net, rgb, depth)
    m = raw_map(p, g, bank, exclude) / float(bank['normal_level'])
    H, W = rgb.shape[:2]
    heat = cv2.GaussianBlur(cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR), (0, 0), 4)
    peak = float(heat.max())
    thr = max(0.7, 0.8 * peak)                             # hottest region of this frame
    mask = (heat > thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    box = None
    if n > 1:
        best = 1 + int(np.argmax([heat[lab == i].sum() for i in range(1, n)]))
        x, y, w, h, _ = st[best]
        box = (int(x), int(y), int(x + w), int(y + h))
    return heat, box, float(m.max())


def show(dataset, folder, out='/tmp/where.jpg'):
    import glob
    bank = load_bank(os.path.join(dataset, 'results', 'patch_bank.npz'))
    net = Net()
    fs = sorted(glob.glob(os.path.join(dataset, folder, '*_rgb.png')))
    tiles = []
    for f in fs[::max(1, len(fs) // 4)][:4]:
        bgr = cv2.imread(f)
        d = cv2.imread(f.replace('_rgb.png', '_depth.png'), cv2.IMREAD_UNCHANGED)
        parts = os.path.relpath(f, dataset).split('/')
        excl = None
        for r in csv.DictReader(open(os.path.join(dataset, 'splits.csv'))):
            if r['file_rgb'] == os.path.relpath(f, dataset):
                excl = f'{r["session"]}|{r["checkpoint"]}|{r["hazard"]}'
                break
        heat, box, peak = localize(net, bank, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), d, exclude=excl)
        vis = render_heat(bgr, heat, box)
        cv2.putText(vis, f'{parts[1]} {parts[2]} peak {peak:.2f}', (4, 14), 0, 0.4, (0, 255, 0), 1)
        tiles.append(vis)
    cv2.imwrite(out, np.hstack(tiles))
    print(out)


def render_heat(bgr, heat, box):
    h = np.clip((heat - 0.45) / (max(float(heat.max()), 0.9) - 0.45), 0, 1)
    col = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)
    a = (h[..., None] ** 1.5 * 0.55)
    vis = (bgr * (1 - a) + col * a).astype(np.uint8)
    if box:
        cv2.rectangle(vis, box[:2], box[2:], (0, 0, 255), 2)
    return vis


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['build', 'show'])
    ap.add_argument('dataset')
    ap.add_argument('folder', nargs='?')
    a = ap.parse_args()
    build(a.dataset) if a.cmd == 'build' else show(a.dataset, a.folder)
