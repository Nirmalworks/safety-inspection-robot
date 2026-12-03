#!/usr/bin/env python3
"""Dashboard visuals for one inspected burst: RGB + SPADE heat map + box, depth with the same box, and an
RGB-D point cloud with the object's 3D box (size, distance). Used by ml/live_hazard.py.

The HAZARD / NORMAL decision is ml/predict.py's (classifier + anomaly score, burst vote). The boxes only show
WHERE: 2D box = hottest region of the SPADE map (ml/where.py); 3D box = depth points in that region that
stand on the fitted floor (ml/ground.py), excluding the background behind the object.
"""
import json
import math
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cutpaste import RGB_OFFSET  # noqa: E402  depth -> RGB pixel offset of this (unregistered) camera
from ground import camera_points, fit_floor_constrained, floor_normal  # noqa: E402

W, H = 640, 480
RED, GREEN, CYAN = (40, 40, 235), (80, 200, 60), (235, 200, 40)          # BGR
_TNR = '/System/Library/Fonts/Supplemental/Times New Roman.ttf'
_TNRB = '/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf'


def _font(size, bold=False):
    try:
        return ImageFont.truetype(_TNRB if bold else _TNR, size)
    except OSError:
        return ImageFont.load_default()


def _text(img, items):
    """items: (xy, text, size, bold, bgr, anchor)"""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for xy, t, size, bold, col, anchor in items:
        d.text(xy, t, font=_font(size, bold), fill=tuple(int(c) for c in col[::-1]), anchor=anchor)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _brackets(img, x0, y0, x1, y1, col, L=18, t=3):
    for (x, y, dx, dy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(img, (x, y), (x + dx * L, y), col, t, cv2.LINE_AA)
        cv2.line(img, (x, y), (x, y + dy * L), col, t, cv2.LINE_AA)


def _hud(img):
    img[::3] = (img[::3] * 0.86).astype(np.uint8)                        # scan lines
    _brackets(img, 8, 8, W - 9, H - 9, CYAN, 26, 2)
    cv2.line(img, (W // 2 - 10, H // 2), (W // 2 + 10, H // 2), CYAN, 1)
    cv2.line(img, (W // 2, H // 2 - 10), (W // 2, H // 2 + 10), CYAN, 1)
    return img


_YOLO = [None]


def persons(bgr, conf=0.4):
    """People in the frame (COCO YOLO26n, pretrained, not trained by us): [(x0, y0, x1, y1, conf)].
    A person is normal at run time (team rule), so these are shown but never called hazards."""
    if _YOLO[0] is None:
        try:
            from ultralytics import YOLO
            w = os.environ.get('AME505_YOLO') or next((p for p in (os.path.expanduser('~/Desktop/AME505_final/yolo26n.pt'),)
                                                       if os.path.exists(p)), 'yolo26n.pt')
            _YOLO[0] = YOLO(w)
        except Exception:  # noqa: BLE001  (no ultralytics: no person filter)
            _YOLO[0] = False
    if not _YOLO[0]:
        return []
    r = _YOLO[0](bgr, verbose=False, classes=[0], conf=conf)[0]
    return [tuple(int(v) for v in b) + (float(c),) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]


def rgb_view(bgr, heat, box, decision, cp, s, share, n, people=()):
    img = cv2.resize(bgr, (W, H))
    hz = decision == 'hazard'
    if hz and heat is not None:
        h = cv2.resize(np.clip((heat - 0.45) / (max(float(heat.max()), 0.9) - 0.45), 0, 1), (W, H))
        col = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)
        a = (h ** 1.5 * 0.5)[..., None]
        img = (img * (1 - a) + col * a).astype(np.uint8)
    img = _hud(img)
    items = []
    cv2.rectangle(img, (0, 0), (W, 40), (0, 0, 0), -1)
    items.append(((16, 20), f'{cp}  ·  {"HAZARD" if hz else "NORMAL"}', 26, True, RED if hz else GREEN, 'lm'))
    items.append(((W - 16, 20), f'{100 * share:.0f} % of {n} frames', 20, False, (230, 230, 230), 'rm'))
    if hz and box:
        x0, y0, x1, y1 = [int(v * 2) for v in box]
        _brackets(img, x0, y0, x1, y1, RED, 22, 4)
        cv2.rectangle(img, (x0, y0), (x1, y1), RED, 1, cv2.LINE_AA)
        ty = y0 - 30 if y0 > 70 else (y1 + 4 if y1 < H - 70 else y0 + 6)
        x0l = min(x0, W - 196)
        cv2.rectangle(img, (x0l, ty), (x0l + 190, ty + 26), RED, -1)
        items.append(((x0l + 8, ty + 13), f'ANOMALY  s = {s:.2f}', 19, True, (255, 255, 255), 'lm'))
    for (px0, py0, px1, py1, pc) in people:
        px0, py0, px1, py1 = px0 * 2, py0 * 2, px1 * 2, py1 * 2
        _brackets(img, px0, max(py0, 44), px1, py1, CYAN, 16, 2)
        items.append(((px0 + 6, max(py0, 44) + 14), f'PERSON {pc:.2f} · not a hazard', 16, True, CYAN, 'lm'))
    items.append(((16, H - 18), 'RGB · SPADE anomaly map (ResNet-18 RGB + HHA)', 17, False, CYAN, 'lm'))
    return _text(img, items)


def depth_view(depth, box_d, dist, decision):
    d = depth.astype(np.float32) / 1000.0
    v = np.clip((d - 0.3) / (4.0 - 0.3), 0, 1)
    img = cv2.applyColorMap((255 - v * 255).astype(np.uint8), cv2.COLORMAP_JET)
    img[d == 0] = (20, 20, 20)
    img = _hud(cv2.resize(img, (W, H), interpolation=cv2.INTER_NEAREST))
    items = [((16, H - 18), 'DEPTH · red = near, blue = far', 17, False, CYAN, 'lm')]
    if decision == 'hazard' and box_d:
        x0, y0, x1, y1 = [int(v * 2) for v in box_d]
        _brackets(img, x0, y0, x1, y1, (255, 255, 255), 22, 4)
        if dist:
            ty = y0 - 30 if y0 > 40 else y1 + 4
            cv2.rectangle(img, (x0, ty), (x0 + 120, ty + 26), (255, 255, 255), -1)
            items.append(((x0 + 8, ty + 13), f'{dist:.2f} m', 20, True, (20, 20, 20), 'lm'))
    return _text(img, items)


def paper_depth(depth, size=(640, 480), max_m=5.0, fill_px=6):
    """Depth as shown in depth-estimation papers (e.g. Monodepth2, Godard et al., ICCV 2019): inverse depth
    (disparity) normalised to its 95th percentile, perceptually uniform 'magma' colour map (near = bright,
    far = dark). Small holes are filled from their neighbours; large holes (no reading) stay black.
    -> (BGR image of `size`, boolean mask of pixels that have depth, at `size`)"""
    d = depth.astype(np.float32) / 1000.0
    valid = (d > 0.15) & (d < max_m)
    disp = np.zeros(d.shape, np.float32)
    disp[valid] = 1.0 / d[valid]
    if valid.any():
        lo, hi = 1.0 / max_m, np.percentile(disp[valid], 95)
        disp = np.clip((disp - lo) / max(hi - lo, 1e-6), 0, 1)
    img8 = (disp * 254 + 1).astype(np.uint8)
    img8[~valid] = 0
    holes = (~valid).astype(np.uint8)
    near = cv2.distanceTransform(holes, cv2.DIST_L2, 3) <= fill_px
    filled = cv2.inpaint(img8, holes, 3, cv2.INPAINT_TELEA)
    have = valid | (near & (holes > 0))
    img8 = cv2.medianBlur(np.where(have, filled, 0).astype(np.uint8), 3)
    big = cv2.resize(img8, size, interpolation=cv2.INTER_CUBIC)
    have_big = cv2.resize(have.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    col = cv2.applyColorMap(big, cv2.COLORMAP_MAGMA)
    col[~have_big] = (0, 0, 0)
    return col, have_big


realsense_depth = paper_depth          # older name


def _project(P, cam):
    """P: N x 3 (x right, y forward, z up) -> pixel coords and view depth."""
    yaw, elev, target, dist, f = cam
    c, s = math.cos(yaw), math.sin(yaw)
    x1 = P[:, 0] * c - P[:, 1] * s
    y1 = P[:, 0] * s + P[:, 1] * c
    tx, ty = target[0] * c - target[1] * s, target[0] * s + target[1] * c
    dv = np.array([0, math.cos(elev), -math.sin(elev)])
    up = np.array([0, math.sin(elev), math.cos(elev)])
    Q = np.stack([x1 - tx, y1 - ty, P[:, 2] - target[2]], 1) + dist * dv
    z = Q @ dv
    return np.stack([W / 2 + f * Q[:, 0] / z, H / 2 - f * (Q @ up) / z], 1), z


def cloud_view(bgr, depth, floor, box_d, decision):
    """RGB-D point cloud above the floor, with the object's 3D box. Returns (image, info or None)."""
    P, v, u = camera_points(depth)
    hgt = floor['height_m'] - P @ floor_normal(floor['pitch_deg'])
    pr = math.radians(floor['pitch_deg'])
    fwd = P[:, 0] * math.cos(pr) - P[:, 2] * math.sin(pr)                # along the floor
    X = np.stack([-P[:, 1], fwd, hgt], 1)                                  # right, forward, up
    uc = np.clip(u + RGB_OFFSET[0], 0, bgr.shape[1] - 1)
    vc = np.clip(v + RGB_OFFSET[1], 0, bgr.shape[0] - 1)
    col = bgr[vc, uc].astype(np.float32)
    keep = (X[:, 1] < 4.5) & (X[:, 2] > -0.05) & (X[:, 2] < 2.0)
    obj, info = np.zeros(len(X), bool), None
    if decision == 'hazard' and box_d:
        x0, y0, x1, y1 = box_d
        inb = (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1) & (X[:, 2] > 0.03)
        if inb.sum() > 40:
            near = np.percentile(X[inb, 1], 20)
            obj = inb & (X[:, 1] < near + 0.45)                            # drop the background behind it
            if obj.sum() > 40:
                lo, hi = np.percentile(X[obj], 3, 0), np.percentile(X[obj], 97, 0)
                lo[2] = 0.0
                size = hi - lo
                if np.median(X[obj, 1]) > 2.5 or max(size[0], size[1]) > 1.2 or hi[2] > 1.6:
                    obj[:] = False                                         # not a compact object on the floor
                    info = {'scene_change': True}
            if obj.sum() > 40:
                lo, hi = np.percentile(X[obj], 3, 0), np.percentile(X[obj], 97, 0)
                lo[2] = 0.0
                info = {'size_m': [round(float(hi[0] - lo[0]), 2), round(float(hi[1] - lo[1]), 2), round(float(hi[2]), 2)],
                        'dist_m': round(float(np.median(X[obj, 1])), 2), 'lo': lo.tolist(), 'hi': hi.tolist()}
    col[obj] = col[obj] * 0.35 + np.array(RED, np.float32) * 0.65
    idx = np.nonzero(keep)[0]
    idx = idx[::2] if len(idx) > 30000 else idx
    if info and info.get('scene_change'):
        info = {'scene_change': True}
    if info and 'lo' in info:                                              # look at the object
        cx, cy = (info['lo'][0] + info['hi'][0]) / 2, (info['lo'][1] + info['hi'][1]) / 2
        cam = (math.radians(-32), math.radians(24), (cx, cy, 0.25), 2.6, 470)
    else:
        cam = (math.radians(-32), math.radians(24), (0.0, 1.8, 0.3), 3.6, 430)
    img = np.full((H, W, 3), (18, 14, 10), np.uint8)
    for gx in np.arange(-2, 2.01, 0.5):                                     # floor grid
        a, _ = _project(np.array([[gx, 0.2, 0], [gx, 4.5, 0]]), cam)
        cv2.line(img, tuple(a[0].astype(int)), tuple(a[1].astype(int)), (70, 60, 30), 1, cv2.LINE_AA)
    for gy in np.arange(0.5, 4.51, 0.5):
        a, _ = _project(np.array([[-2, gy, 0], [2, gy, 0]]), cam)
        cv2.line(img, tuple(a[0].astype(int)), tuple(a[1].astype(int)), (70, 60, 30), 1, cv2.LINE_AA)
    px, z = _project(X[idx], cam)
    order = np.argsort(-z)
    px, c2 = px[order].astype(int), col[idx][order].astype(np.uint8)
    ok = (px[:, 0] >= 1) & (px[:, 0] < W - 1) & (px[:, 1] >= 1) & (px[:, 1] < H - 1)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        img[px[ok, 1] + dy, px[ok, 0] + dx] = c2[ok]
    r, _ = _project(np.array([[0, 0, 0]]), cam)                             # robot
    cv2.circle(img, tuple(r[0].astype(int)), 7, CYAN, -1)
    items = [((16, H - 18), 'RGB-D POINT CLOUD · floor fitted per frame (RANSAC)', 17, False, CYAN, 'lm'),
             ((W - 16, H - 18), 'grid 0.5 m', 16, False, (150, 150, 150), 'rm')]
    if info and 'lo' in info:
        lo, hi = info['lo'], info['hi']
        C = np.array([[x, y, zz] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for zz in (lo[2], hi[2])])
        q, _ = _project(C, cam)
        q = q.astype(int)
        for i, j in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)):
            cv2.line(img, tuple(q[i]), tuple(q[j]), RED, 2, cv2.LINE_AA)
        top = q[np.argmin(q[:, 1])]
        tx, ty = int(min(max(top[0] - 90, 6), W - 250)), int(max(top[1] - 34, 48))
        cv2.rectangle(img, (tx, ty), (tx + 244, ty + 26), RED, -1)
        s = info['size_m']
        items.append(((tx + 8, ty + 13), f'OBJECT {s[0]:.2f}×{s[1]:.2f}×{s[2]:.2f} m · {info["dist_m"]:.2f} m', 17, True,
                      (255, 255, 255), 'lm'))
    img = _hud(img)
    cv2.rectangle(img, (0, 0), (W, 40), (0, 0, 0), -1)
    obj3d = bool(info and 'lo' in info)
    title = '3D DETECTION' if obj3d else ('SCENE CHANGE · no object on the floor' if info else '3D VIEW')
    items.append(((16, 20), title, 24, True, RED if (obj3d or info) else GREEN, 'lm'))
    return _text(img, items), (info if obj3d else None)


def pick_frame(net, bank, candidates, k=6):
    """Representative frame of a hazard burst: among the highest-scoring frames, prefer those without a person
    (YOLO), then take the one whose anomaly region is most compact (a standing object)."""
    from where import localize
    spread = sorted(candidates, key=lambda c: c[0])
    spread = spread[::max(1, len(spread) // 30)]                       # ~30 frames across the whole burst
    free = [c for c in spread if not persons(cv2.imread(c[0]))]        # prefer frames without people (YOLO)
    top = sorted(free or spread, key=lambda c: -c[1])[:k]
    best, best_area = top[0], None
    for path, sc in top:
        bgr = cv2.imread(path)
        depth = cv2.imread(path.replace('_rgb.png', '_depth.png'), cv2.IMREAD_UNCHANGED)
        _, box, peak = localize(net, bank, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth)
        if box is None:
            continue
        area = (box[2] - box[0]) * (box[3] - box[1]) / peak
        if best_area is None or area < best_area:
            best, best_area = (path, sc), area
    return best


def make_assets(net, bank, rgb_path, depth_path, decision, cp, s, share, n):
    """-> dict of BGR images {'rgb', 'depth', 'cloud'} and a json-able dict with the geometry."""
    from where import localize
    bgr = cv2.imread(rgb_path)
    depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    heat, box, peak = localize(net, bank, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth)
    box_d = None
    if box:
        x0, y0, x1, y1 = box
        box_d = (max(x0 - RGB_OFFSET[0], 0), max(y0 - RGB_OFFSET[1], 0), min(x1 - RGB_OFFSET[0], 319), min(y1 - RGB_OFFSET[1], 239))
    floor = fit_floor_constrained(depth)
    cloud, info = cloud_view(bgr, depth, floor, box_d, decision)
    imgs = {'rgb': rgb_view(bgr, heat, box, decision, cp, s, share, n, persons(bgr)),
            'depth': depth_view(depth, box_d, info['dist_m'] if info else None, decision),
            'cloud': cloud}
    geo = {'box_rgb': box, 'heat_peak': round(peak, 3), 'object': {k: info[k] for k in ('size_m', 'dist_m')} if info else None,
           'floor': {'pitch_deg': round(floor['pitch_deg'], 1), 'height_m': round(floor['height_m'], 3)}}
    return imgs, geo


if __name__ == '__main__':                                                 # quick look: hazard_viz.py <dataset> <burst folder>
    import glob
    from where import Net, load_bank
    ds, folder = sys.argv[1], sys.argv[2]
    net, bank = Net(), load_bank(os.path.join(ds, 'results', 'patch_bank.npz'))
    f = sorted(glob.glob(os.path.join(ds, folder, '*_rgb.png')))[5]
    imgs, geo = make_assets(net, bank, f, f.replace('_rgb.png', '_depth.png'), 'hazard', folder.split('/')[-1], 0.9, 1.0, 30)
    cv2.imwrite('/tmp/viz.jpg', np.hstack([imgs['rgb'], imgs['depth'], imgs['cloud']]))
    print(json.dumps(geo))
