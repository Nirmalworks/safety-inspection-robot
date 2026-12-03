#!/usr/bin/env python3
"""Is the PATHWAY in front of the robot blocked? Depth / 3D decision, low level only.

    python3 ml/pathway.py <dataset with index.csv> [--labels labels.csv] [--out DIR]

Team definition (2026-11-30): a hazard is something standing in the walkway in front of the robot.
Tables, benches and cabinets beside the path are not hazards; an open doorway is normal; chairs or any
other object blocking the path are hazards; a person is normal (re-check later).

Per frame (only the photos taken AT THE SPOT; nudged photos are not used for the decision):
 1. depth -> 3D points; floor plane fitted on this frame (RANSAC, ml/ground.py), so the points are in a
    floor frame: right, forward, up (metres).
 2. pathway zone: a box on the floor in front of the robot, 0.40-2.0 m ahead, 0.80 m wide (robot width +
    margin), 5-60 cm above the floor ("low level": below table tops, above floor clutter and cables).
 3. structures are not hazards: large vertical flat surfaces at any angle (walls, doors, cabinet and bench
    fronts; RANSAC planes whose points span >= 0.5 m of height and reach above the low band) are removed
    (only the surface itself: >= 0.5 m wide, >= 0.4 m tall, reaching above 0.5 m).
 4. people are removed (COCO YOLO person boxes, if ultralytics is installed).
 5. top-down occupancy grid of the zone (5 cm cells, >= 3 points per cell); the largest connected blob
    of occupied cells is the obstacle (>= MIN_CELLS cells, 0.015 m2).
 6. can a person walk through? The widest straight free passage at low level (objects and structures
    both block it). HAZARD = an object is in the path AND the free passage is narrower than 0.71 m, the
    minimum width of an exit route in OSHA 29 CFR 1910.37(a)(3). Things beside the path leave the
    passage open, so they are normal.
 7. naming (optional): each obstacle region is cropped from the colour image and named zero-shot by
    CLIP (Radford et al., ICML 2021) against a list of words; nothing is trained on our data.
Burst decision: HAZARD if more than half of the at-the-spot frames are HAZARD.
"""
import argparse
import collections
import csv
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ground import camera_points, fit_floor_constrained, floor_normal  # noqa: E402

ZONE = {'fwd_min': 0.40, 'fwd_max': 2.0, 'half_width': 0.40, 'z_min': 0.05, 'z_max': 0.60}
CELL, MIN_PTS, MIN_CELLS = 0.05, 3, 6
OSHA_WIDTH = 0.71            # 29 CFR 1910.37(a)(3): an exit route must be at least 28 in (0.71 m) wide
HFOV = math.radians(58)      # Astra colour/depth horizontal field of view


def floor_frame(depth, floor):
    P, v, u = camera_points(depth)
    pr = math.radians(floor['pitch_deg'])
    up = floor['height_m'] - P @ floor_normal(floor['pitch_deg'])
    fwd = P[:, 0] * math.cos(pr) - P[:, 2] * math.sin(pr)
    return np.stack([-P[:, 1], fwd, up], 1), v, u


def structures(X, zone, rng=None, max_planes=4):
    """Large vertical flat surfaces near the path (walls, doors, cabinet and bench fronts), at any angle:
    RANSAC planes with a near-horizontal normal whose inliers span >= 0.5 m of height and reach above the
    low band. Returns a boolean mask of points on, or behind, such a surface."""
    rng = rng or np.random.default_rng(0)
    hw = zone['half_width'] + 0.3
    near = (np.abs(X[:, 0]) <= hw) & (X[:, 1] > 0.2) & (X[:, 1] < zone['fwd_max'] + 0.6) & (X[:, 2] > 0.03) & (X[:, 2] < 2.0)
    idx = np.nonzero(near)[0]
    out = np.zeros(len(X), bool)
    for _ in range(max_planes):
        if len(idx) < 400:
            break
        S = X[idx[rng.choice(len(idx), min(len(idx), 6000), replace=False)]]
        best, best_n = None, 0
        for _ in range(250):
            a, b, c = S[rng.choice(len(S), 3, replace=False)]
            n = np.cross(b - a, c - a)
            nn = np.linalg.norm(n)
            if nn < 1e-6:
                continue
            n /= nn
            if abs(n[2]) > 0.3:                       # not vertical
                continue
            k = int((np.abs((S - a) @ n) < 0.025).sum())
            if k > best_n:
                best, best_n = (a, n), k
        if best is None or best_n < 0.12 * len(S):
            break
        a, n = best
        dist = (X[idx] - a) @ n
        inl = np.abs(dist) < 0.03
        H = X[idx[inl], 2]
        Q = X[idx[inl]]
        along = Q[:, :2] @ np.array([-n[1], n[0]])    # horizontal extent along the surface
        wide = np.percentile(along, 97) - np.percentile(along, 3)
        if len(H) < 300 or np.ptp(H) < 0.4 or np.percentile(H, 97) < 0.5 or wide < 0.5:
            idx = idx[~inl]                          # small or low flat face (a box side): keep it
            continue
        out[idx[inl]] = True
        idx = idx[~inl]
    return out


def res_struct(struct):
    return struct


def analyze(depth, people_depth_boxes=(), zone=None):
    zone = {**ZONE, **(zone or {})}
    floor = fit_floor_constrained(depth)
    X, v, u = floor_frame(depth, floor)
    keep = np.ones(len(X), bool)
    for (x0, y0, x1, y1) in people_depth_boxes:
        keep &= ~((u >= x0) & (u <= x1) & (v >= y0) & (v <= y1))
    struct = structures(X, zone)
    people_or_kept = keep.copy()
    keep &= ~struct
    wall, fmax = None, zone['fwd_max']
    inz = keep & (X[:, 1] >= zone['fwd_min']) & (X[:, 1] <= fmax) & (np.abs(X[:, 0]) <= zone['half_width']) \
        & (X[:, 2] >= zone['z_min']) & (X[:, 2] <= zone['z_max'])
    nx, ny = int(2 * zone['half_width'] / CELL), int(math.ceil((zone['fwd_max'] - zone['fwd_min']) / CELL))
    grid = np.zeros((ny, nx), np.int32)
    gi = np.clip(((X[inz, 1] - zone['fwd_min']) / CELL).astype(int), 0, ny - 1)
    gj = np.clip(((X[inz, 0] + zone['half_width']) / CELL).astype(int), 0, nx - 1)
    np.add.at(grid, (gi, gj), 1)
    occ = (grid >= MIN_PTS).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(occ, 8)
    best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else 0
    cells = int(st[best, cv2.CC_STAT_AREA]) if best else 0
    blob = (lab == best) if best else np.zeros_like(occ, bool)
    obj = np.zeros(len(X), bool)
    if best:
        obj[np.nonzero(inz)[0][blob[gi, gj]]] = True
    nearest = float(zone['fwd_min'] + CELL * np.nonzero(blob.any(1))[0].min()) if best else None
    # can a person still walk through? widest straight free passage at low level, objects AND structures
    # block it; unseen floor (outside the camera's view) is not counted as blocked
    W = 1.6
    nb = int(W / CELL)
    lat = -W / 2 + CELL * (np.arange(nb) + 0.5)
    band = keep_all = (X[:, 1] >= zone['fwd_min']) & (X[:, 1] <= fmax) & (X[:, 2] >= zone['z_min']) & (X[:, 2] <= zone['z_max'])
    blocked_by = np.zeros(nb, np.int8)               # 0 free, 1 structure, 2 object
    side = X[:, 1] < 1.2                              # walls / cabinets narrow the path only beside the robot;
    for m, code in ((band & res_struct(struct) & people_or_kept & side, 1), (band & keep, 2)):   # a door ahead is the way, not a block
        cnt = np.bincount(np.clip(((X[m, 0] + W / 2) / CELL).astype(int), 0, nb - 1), minlength=nb)
        blocked_by[cnt >= MIN_PTS] = np.maximum(blocked_by[cnt >= MIN_PTS], code)
    runs, cur = [], None
    for j in range(nb):
        if blocked_by[j] == 0:
            cur = [j, j] if cur is None else [cur[0], j]
        else:
            if cur:
                runs.append(cur)
            cur = None
    if cur:
        runs.append(cur)
    widths = [(r[1] - r[0] + 1) * CELL for r in runs if lat[r[0]] <= 0.4 and lat[r[1]] >= -0.4]
    free_w = max(widths) if widths else 0.0
    obj_in_path = bool(((blocked_by == 2) & (np.abs(lat) <= zone['half_width'])).any()) and cells >= MIN_CELLS
    hazard = obj_in_path and free_w < OSHA_WIDTH
    comps = []                                       # every obstacle blob in the path: pixel coordinates
    inz_idx = np.nonzero(inz)[0]
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= MIN_CELLS:
            sel = inz_idx[(lab == k)[gi, gj]]
            comps.append({'cells': int(st[k, cv2.CC_STAT_AREA]), 'u': u[sel], 'v': v[sel], 'idx': sel,
                          'dist_m': round(float(np.median(X[sel, 1])), 2), 'height_m': round(float(np.percentile(X[sel, 2], 95)), 2)})
    comps.sort(key=lambda c: -c['cells'])
    return {'hazard': hazard, 'free_width_m': round(free_w, 2), 'blocked_cols': blocked_by.tolist(), 'blobs': comps, 'cells': cells, 'area_m2': round(cells * CELL * CELL, 3),
            'nearest_m': round(nearest, 2) if nearest else None, 'wall_m': round(wall, 2) if wall else None,
            'fwd_max': fmax, 'floor': floor, 'struct': struct, 'X': X, 'v': v, 'u': u, 'inzone': inz, 'obj': obj, 'grid': occ, 'blob': blob,
            'zone': zone}


def spot_frames(rows):
    """Rows of the photos taken at the spot (position 1); nudged photos are left out."""
    at = [r for r in rows if r.get('note', '').endswith('at the spot')]
    return at or rows


def bursts_of(dataset):
    rows = list(csv.DictReader(open(os.path.join(dataset, 'dataset', 'index.csv'))))
    g = collections.OrderedDict()
    for r in rows:
        g.setdefault(r['file_rgb'].rsplit('_', 2)[0], []).append(r)
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--labels')
    ap.add_argument('--frames', type=int, default=10, help='at-the-spot frames used per burst')
    ap.add_argument('--out', default='pathway_results.csv')
    a = ap.parse_args()
    try:
        from hazard_viz import persons
    except Exception:  # noqa: BLE001
        persons = lambda bgr: []  # noqa: E731
    from cutpaste import RGB_OFFSET
    lab = {}
    if a.labels:
        for r in csv.DictReader(open(a.labels)):
            lab[r['burst']] = (r.get('label') or r.get('my_label') or '').strip().rstrip('?')
    out = []
    for tag, rows in bursts_of(a.dataset).items():
        rs = spot_frames(rows)
        if len(rs) < 5:
            continue
        rs = [rs[i] for i in np.linspace(0, len(rs) - 1, min(a.frames, len(rs))).round().astype(int)]
        res = []
        for r in rs:
            bgr = cv2.imread(os.path.join(a.dataset, 'dataset', r['file_rgb']))
            d = cv2.imread(os.path.join(a.dataset, 'dataset', r['file_depth']), cv2.IMREAD_UNCHANGED)
            ppl = [(x0 - RGB_OFFSET[0], y0 - RGB_OFFSET[1], x1 - RGB_OFFSET[0], y1 - RGB_OFFSET[1])
                   for x0, y0, x1, y1, _ in persons(bgr)]
            res.append(analyze(d, ppl))
        share = float(np.mean([x['hazard'] for x in res]))
        o = {'burst': tag.split('/')[-1], 'checkpoint': rows[0]['checkpoint'], 'frames_used': len(res),
             'decision': 'hazard' if share > 0.5 else 'normal', 'pct_frames_blocked': round(100 * share),
             'max_area_m2': max(x['area_m2'] for x in res),
             'nearest_m': min([x['nearest_m'] for x in res if x['nearest_m']] or [None]) if any(x['nearest_m'] for x in res) else '',
             'label': lab.get(tag.split('/')[-1], '')}
        out.append(o)
        print(f"{o['checkpoint']} {o['burst'][-6:]} {o['decision']:6s} {o['pct_frames_blocked']:3d}% area {o['max_area_m2']:.3f} label {o['label']}", flush=True)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    L = [o for o in out if o['label'] in ('hazard', 'normal')]
    if L:
        hz = [o for o in L if o['label'] == 'hazard']
        nz = [o for o in L if o['label'] == 'normal']
        print(f"\nhazards caught {sum(o['decision'] == 'hazard' for o in hz)}/{len(hz)} · "
              f"clear flagged {sum(o['decision'] == 'hazard' for o in nz)}/{len(nz)} · "
              f"correct {sum(o['decision'] == o['label'] for o in L)}/{len(L)}")


if __name__ == '__main__':
    main()


# ---------------------------------------------------------------- visuals: depth + 3D pathway scene
def render(bgr, depth, res, people=(), names=()):
    """-> (depth view, 3D view) 640 x 480 BGR images of the pathway decision."""
    from hazard_viz import CYAN, GREEN, RED, W, H, _hud, _project, _text, _brackets
    from cutpaste import RGB_OFFSET
    X, v, u = res['X'], res['v'], res['u']
    hz, z = res['hazard'], res['zone']
    # depth view: RealSense-style colour, path tinted green, obstacle tinted red with a white outline
    from hazard_viz import paper_depth
    img, _ = paper_depth(depth, (W, H))
    def mask_of(sel):
        m = np.zeros(depth.shape, np.uint8)
        m[v[sel], u[sel]] = 255
        m = cv2.dilate(m, np.ones((3, 3), np.uint8))
        return cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0
    zz = res['zone']
    floor_path = (np.abs(X[:, 0]) <= zz['half_width']) & (X[:, 1] >= zz['fwd_min']) & (X[:, 1] <= res['fwd_max']) & (X[:, 2] < zz['z_min'])
    zm, om = mask_of(floor_path), mask_of(res['obj'])
    for m, c, a in ((zm, (90, 210, 90), 0.15), (om, (235, 215, 40), 0.25)):
        img[m] = (img[m] * (1 - a) + np.array(c) * a).astype(np.uint8)
    for m, c in ((zm, (90, 210, 90)), (om, (235, 215, 40))):
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, [k for k in cnts if cv2.contourArea(k) > 80], -1, c, 2, cv2.LINE_AA)
    img = _hud(img)
    cv2.rectangle(img, (0, H - 34), (W, H), (0, 0, 0), -1)
    cv2.rectangle(img, (0, 0), (W, 40), (0, 0, 0), -1)
    items = [((16, 20), 'DEPTH · inverse depth (magma) · pathway', 22, True, RED if hz else GREEN, 'lm'),
             ((16, H - 18), 'near = bright, far = dark · green outline = walkable path · cyan = obstacle', 16, False, (255, 255, 255), 'lm')]
    depth_img = _text(img, items)
    # 3D scene: points up to 1.5 m, path box on the floor
    col = np.full((len(X), 3), 110, np.float32)
    uc = np.clip(u + RGB_OFFSET[0], 0, bgr.shape[1] - 1)
    vc = np.clip(v + RGB_OFFSET[1], 0, bgr.shape[0] - 1)
    col = bgr[vc, uc].astype(np.float32) * 0.55
    col[res['struct']] = col[res['struct']] * 0.4 + np.array((150, 120, 50)) * 0.6
    col[res['obj']] = col[res['obj']] * 0.2 + np.array(RED, np.float32) * 0.8
    keep = (X[:, 1] < 3.5) & (X[:, 2] > -0.05) & (X[:, 2] < 1.5)
    idx = np.nonzero(keep)[0][::2]
    cam = (math.radians(-35), math.radians(30), (0.0, 1.3, 0.2), 3.0, 470)
    img = np.full((H, W, 3), (18, 14, 10), np.uint8)
    for gx in np.arange(-1.5, 1.51, 0.5):
        a, _ = _project(np.array([[gx, 0.0, 0], [gx, 3.5, 0]]), cam)
        cv2.line(img, tuple(a[0].astype(int)), tuple(a[1].astype(int)), (60, 50, 25), 1, cv2.LINE_AA)
    for gy in np.arange(0.5, 3.51, 0.5):
        a, _ = _project(np.array([[-1.5, gy, 0], [1.5, gy, 0]]), cam)
        cv2.line(img, tuple(a[0].astype(int)), tuple(a[1].astype(int)), (60, 50, 25), 1, cv2.LINE_AA)
    px, zz = _project(X[idx], cam)
    o = np.argsort(-zz)
    px, c2 = px[o].astype(int), col[idx][o].astype(np.uint8)
    ok = (px[:, 0] >= 1) & (px[:, 0] < W - 1) & (px[:, 1] >= 1) & (px[:, 1] < H - 1)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        img[px[ok, 1] + dy, px[ok, 0] + dx] = c2[ok]
    hw, f0, f1, z0, z1 = z['half_width'], z['fwd_min'], res['fwd_max'], z['z_min'], z['z_max']
    C = np.array([[x, y, h] for x in (-hw, hw) for y in (f0, f1) for h in (z0, z1)])
    q, _ = _project(C, cam)
    q = q.astype(int)
    bc = RED if hz else GREEN
    floor_poly = np.array([q[0], q[2], q[6], q[4]])
    ov = img.copy()
    cv2.fillPoly(ov, [floor_poly], bc)
    img = cv2.addWeighted(ov, 0.18, img, 0.82, 0)
    for i, j in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)):
        cv2.line(img, tuple(q[i]), tuple(q[j]), bc, 2, cv2.LINE_AA)
    r0, _ = _project(np.array([[0, 0, 0]]), cam)
    cv2.circle(img, tuple(r0[0].astype(int)), 8, CYAN, -1)
    # free walking width line at the narrowest point, and name chips at each named obstacle
    img = _hud(img)
    chips = []
    for b, nm in zip(res.get('blobs', []), names):
        c3 = X[b['idx']].mean(0)
        c3[2] = max(X[b['idx'], 2].max(), 0.2) + 0.12
        q2, _ = _project(c3[None], cam)
        x, y = int(q2[0, 0]), int(q2[0, 1])
        txt = label_text(nm)
        cv2.line(img, (x, y), (x, y + 18), (255, 255, 255), 1, cv2.LINE_AA)
        chips.append(((x, y - 10), txt, 17, True, (255, 255, 255), 'mm'))
    cv2.rectangle(img, (0, 0), (W, 40), (0, 0, 0), -1)
    fw = res.get('free_width_m', 0)
    msg = (f'PATH BLOCKED · free width {fw:.2f} m < 0.71 m (OSHA)' if hz else f'PATH CLEAR · free width {fw:.2f} m')
    items = chips + [((16, 20), msg, 22, True, bc, 'lm'),
             ((16, H - 18), f'3D · path box {2 * hw:.1f} m wide, {f0:.1f}-{f1:.1f} m ahead, {100 * z0:.0f}-{100 * z1:.0f} cm high',
              16, False, CYAN, 'lm')]
    return depth_img, _text(img, items)


# ---------------------------------------------------------------- zero-shot naming (CLIP)
WORDS = ['chair', 'office chair', 'stool', 'backpack', 'trash can', 'shoe', 'boot', 'tote bag', 'shopping bag',
         'lab coat', 'jacket', 'pile of clothes', 'cardboard box', 'white box', 'wooden crate', 'cardboard tube',
         'yellow mop bucket', 'mop', 'broom', 'toolbox', 'wire cart', 'leaning board', 'cable', 'bottle']
_CLIP = {}


def name_blobs(bgr, blobs, words=WORDS, top=2):
    """Name each obstacle blob zero-shot with CLIP ViT-B/32 (Radford et al., ICML 2021); nothing trained by us.
    -> [(name, probability, (x0, y0, x1, y1) in RGB pixels)]"""
    from cutpaste import RGB_OFFSET
    try:
        import torch
        import clip
        from PIL import Image
    except ImportError:
        return []
    if not _CLIP:
        try:
            import certifi
            os.environ.setdefault('SSL_CERT_FILE', certifi.where())
        except ImportError:
            pass
        dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
        m, prep = clip.load('ViT-B/32', device=dev)
        with torch.no_grad():
            T = m.encode_text(clip.tokenize([f'a photo of a {w} on the floor' for w in words]).to(dev))
        _CLIP.update(m=m, prep=prep, dev=dev, T=T / T.norm(dim=-1, keepdim=True), torch=torch, Image=Image)
    out = []
    H, W = bgr.shape[:2]
    for b in blobs[:top]:
        uu, vv = b['u'] + RGB_OFFSET[0], b['v'] + RGB_OFFSET[1]
        x0, x1, y0, y1 = np.percentile(uu, 2), np.percentile(uu, 98), np.percentile(vv, 2), np.percentile(vv, 98)
        pw, ph = (x1 - x0) * 0.2 + 8, (y1 - y0) * 0.2 + 8
        x0, x1 = int(max(0, x0 - pw)), int(min(W - 1, x1 + pw))
        y0, y1 = int(max(0, y0 - ph)), int(min(H - 1, y1 + ph))
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        crop = _CLIP['Image'].fromarray(cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
        with _CLIP['torch'].no_grad():
            I = _CLIP['m'].encode_image(_CLIP['prep'](crop).unsqueeze(0).to(_CLIP['dev']))
            I = I / I.norm(dim=-1, keepdim=True)
            p = (100 * I @ _CLIP['T'].T).softmax(-1)[0].cpu().numpy()
        k = int(p.argmax())
        out.append((words[k], float(p[k]), (x0, y0, x1, y1)))
    return out


UNKNOWN_BELOW = 0.30          # CLIP probability below this: say "unknown object" instead of a wrong word


def label_text(nm):
    name, p, _ = nm
    return f'looks like: {name} {100 * p:.0f}%' if p >= UNKNOWN_BELOW else 'unknown object'
