#!/usr/bin/env python3
"""Multi-view 3D scene of one checkpoint from a nudged burst (straight photo + left/right/slide nudges).

    python3 ml/scene3d.py <dataset folder with index.csv> <session> <checkpoint> --out DIR [--nudge-cm 5 --nudge-deg 8]

"Burst here" with positions > 1 takes photos at the spot, then turns / slides the robot (ame505_bringup/burst.py
NUDGES, in units of nudge_cm and nudge_deg). Each photo becomes a coloured point cloud in a floor frame
(ml/ground.py floor fit), is moved by its nudge into the frame of the straight photo, and all are merged
(1.5 cm voxels). The pathway decision (ml/pathway.py) always uses the STRAIGHT photo; the nudges only widen
the 3D scene. Nudges are placed at their nominal size (the robot's own odometry is not logged per photo),
so the merge is approximate (about +-2 cm / 1 deg).
Writes scene3d_<session>_<cp>.png (straight view vs all views merged) and .ply (open in MeshLab or the
dashboard's 3D viewer).
"""
import argparse
import collections
import csv
import math
import os
import re
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cutpaste import RGB_OFFSET  # noqa: E402
from ground import fit_floor_constrained  # noqa: E402
from hazard_viz import CYAN, GREEN, RED, _hud, _project, _text  # noqa: E402
from pathway import analyze, floor_frame  # noqa: E402

NUDGES = [(0, 0, 0), (0, 0, 1), (0, 0, -1), (0, 0, 2), (0, 0, -2), (0, 1, 0), (0, -1, 0),
          (-1, 0, 0), (0, 1, 1), (0, -1, -1), (-1, 1, -1), (-1, -1, 1)]          # = burst.py NUDGES


def cloud(root, r):
    bgr = cv2.imread(os.path.join(root, r['file_rgb']))
    d = cv2.imread(os.path.join(root, r['file_depth']), cv2.IMREAD_UNCHANGED)
    X, v, u = floor_frame(d, fit_floor_constrained(d))
    c = bgr[np.clip(v + RGB_OFFSET[1], 0, 239), np.clip(u + RGB_OFFSET[0], 0, 319)]
    keep = (X[:, 1] < 4.0) & (X[:, 2] > -0.05) & (X[:, 2] < 1.6)
    return X[keep], c[keep], bgr, d


def to_spot(X, k, cm, deg):
    f, l, t = NUDGES[k]
    f, l, t = f * cm / 100, l * cm / 100, math.radians(t * deg)
    xr, yr = X[:, 1], -X[:, 0]                       # robot frame: forward, left
    xs = f + math.cos(t) * xr - math.sin(t) * yr
    ys = l + math.sin(t) * xr + math.cos(t) * yr
    return np.stack([-ys, xs, X[:, 2]], 1)


def voxel(X, C, size=0.015):
    key = np.floor(X / size).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return X[idx], C[idx]


def draw(X, C, res, title, sub, cam, size=(960, 640)):
    W, H = size
    img = np.full((H, W, 3), (20, 15, 10), np.uint8)
    for gx in np.arange(-2, 2.01, 0.5):
        a, _ = _project(np.array([[gx, 0, 0], [gx, 4, 0]]), cam, )
        cv2.line(img, tuple((a[0] * [W / 640, H / 480]).astype(int)), tuple((a[1] * [W / 640, H / 480]).astype(int)), (70, 55, 25), 1, cv2.LINE_AA)
    for gy in np.arange(0, 4.01, 0.5):
        a, _ = _project(np.array([[-2, gy, 0], [2, gy, 0]]), cam)
        cv2.line(img, tuple((a[0] * [W / 640, H / 480]).astype(int)), tuple((a[1] * [W / 640, H / 480]).astype(int)), (70, 55, 25), 1, cv2.LINE_AA)
    px, z = _project(X, cam)
    px = (px * [W / 640, H / 480]).astype(int)
    o = np.argsort(-z)
    px, c2 = px[o], C[o]
    ok = (px[:, 0] >= 1) & (px[:, 0] < W - 2) & (px[:, 1] >= 1) & (px[:, 1] < H - 2)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2)):
        img[px[ok, 1] + dy, px[ok, 0] + dx] = c2[ok]
    z0, hw, f0, f1 = res['zone']['z_min'], res['zone']['half_width'], res['zone']['fwd_min'], res['fwd_max']
    zc = np.array([[x, y, h] for x in (-hw, hw) for y in (f0, f1) for h in (z0, res['zone']['z_max'])])
    q, _ = _project(zc, cam)
    q = (q * [W / 640, H / 480]).astype(int)
    bc = RED if res['hazard'] else GREEN
    ov = img.copy()
    cv2.fillPoly(ov, [np.array([q[0], q[2], q[6], q[4]])], bc)
    img = cv2.addWeighted(ov, 0.16, img, 0.84, 0)
    for i, j in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)):
        cv2.line(img, tuple(q[i]), tuple(q[j]), bc, 2, cv2.LINE_AA)
    r0, _ = _project(np.array([[0, 0, 0]]), cam)
    r0 = (r0 * [W / 640, H / 480]).astype(int)
    cv2.circle(img, tuple(r0[0]), 9, CYAN, -1)
    img = _hud(img)
    cv2.rectangle(img, (0, 0), (W, 44), (0, 0, 0), -1)
    return _text(img, [((16, 22), title, 24, True, bc, 'lm'), ((16, H - 20), sub, 17, False, CYAN, 'lm')])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('root')
    ap.add_argument('session')
    ap.add_argument('checkpoint')
    ap.add_argument('--out', required=True)
    ap.add_argument('--nudge-cm', type=float, default=5.0)
    ap.add_argument('--nudge-deg', type=float, default=8.0)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(os.path.join(a.root, 'index.csv')))
            if r['session'] == a.session and r['checkpoint'] == a.checkpoint]
    pos = collections.defaultdict(list)
    for r in rows:
        m = re.match(r'burst (\d+)/(\d+)', r['note'])
        if m and int(m.group(2)) > 1:
            pos[int(m.group(1)) - 1].append(r)
    if 0 not in pos:
        raise SystemExit('no nudged burst (positions > 1) for this checkpoint')
    straight = pos[0][len(pos[0]) // 2]
    Xs, Cs, bgr, d = cloud(a.root, straight)
    res = analyze(d)                                   # decision: the straight photo only
    allX, allC = [Xs], [Cs]
    for k in sorted(pos):
        if k == 0:
            continue
        X, C, _, _ = cloud(a.root, pos[k][len(pos[k]) // 2])
        allX.append(to_spot(X, k, a.nudge_cm, a.nudge_deg))
        allC.append(C)
    MX, MC = voxel(np.vstack(allX), np.vstack(allC))
    SX, SC = voxel(Xs, Cs)
    # obstacle points of the straight analysis drawn red in both views
    obj = res['X'][res['obj']]
    SX2, SC2 = np.vstack([SX, obj]), np.vstack([SC, np.tile(np.array(RED, np.uint8), (len(obj), 1))])
    MX2, MC2 = np.vstack([MX, obj]), np.vstack([MC, np.tile(np.array(RED, np.uint8), (len(obj), 1))])
    cam = (math.radians(-30), math.radians(32), (0.0, 1.5, 0.2), 3.6, 430)
    verdict = (f'PATH BLOCKED · free width {res["free_width_m"]:.2f} m < 0.71 m (OSHA)' if res['hazard']
               else f'PATH CLEAR · free width {res["free_width_m"]:.2f} m')
    left = draw(SX2, SC2, res, 'STRAIGHT PHOTO ONLY', f'1 view · {len(SX):,} points · decision: {verdict}', cam)
    right = draw(MX2, MC2, res, f'{len(allX)} VIEWS MERGED (straight + nudges)',
                 f'{len(allX)} views · {len(MX):,} points (1.5 cm voxels) · wider scene, same decision', cam)
    canvas = np.full((640 + 110, 1920, 3), (16, 12, 10), np.uint8)
    canvas[80:720] = np.hstack([left, right])
    canvas = _text(canvas, [((30, 40), f'{a.checkpoint} · 3D scene from one nudged burst ({a.session})', 34, True, (240, 240, 240), 'lm'),
                            ((1890, 40), verdict, 24, True, RED if res['hazard'] else GREEN, 'rm'),
                            ((30, 735), 'Each nudged photo → point cloud on its own fitted floor → moved by its nudge (5 cm slide, 8° turn) '
                             '→ merged. The hazard decision always uses the straight photo.', 18, False, (190, 190, 190), 'lm')])
    os.makedirs(a.out, exist_ok=True)
    png = os.path.join(a.out, f'scene3d_{a.session}_{a.checkpoint}.png')
    cv2.imwrite(png, canvas)
    ply = png.replace('.png', '.ply')
    with open(ply, 'w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(MX)}\nproperty float x\nproperty float y\nproperty float z\n'
                'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for p, c in zip(MX, MC):
            f.write(f'{p[1]:.3f} {-p[0]:.3f} {p[2]:.3f} {c[2]} {c[1]} {c[0]}\n')
    print(png, ply, f'{len(allX)} views', verdict)


if __name__ == '__main__':
    main()
