#!/usr/bin/env python3
"""One picture per inspected burst for slides: RGB (people + named obstacles) | depth with the pathway |
3D point-cloud scene with the path box and the OSHA free-width verdict.

    python3 ml/showcase.py <folder with dataset/index.csv> <burst id> [<burst id> ...] --out DIR
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cutpaste import RGB_OFFSET  # noqa: E402
from hazard_viz import CYAN, GREEN, RED, _brackets, _hud, _text, persons  # noqa: E402
from pathway import analyze, label_text, name_blobs, render  # noqa: E402


def rgb_panel(bgr, people, names, hz):
    img = _hud(cv2.resize(bgr, (640, 480)))
    items = []
    for (x0, y0, x1, y1, c) in people:
        _brackets(img, 2 * x0, max(2 * y0, 44), 2 * x1, 2 * y1, CYAN, 16, 2)
        items.append(((2 * x0 + 6, max(2 * y0, 44) + 14), f'PERSON {c:.2f} · not a hazard', 15, True, CYAN, 'lm'))
    for nm in names:
        x0, y0, x1, y1 = [2 * v for v in nm[2]]
        col = RED if hz else (60, 200, 255)
        _brackets(img, x0, y0, x1, y1, col, 20, 3)
        txt = label_text(nm)
        ty = y0 - 28 if y0 > 70 else y1 + 4
        w = 12 + 9 * len(txt)
        cv2.rectangle(img, (x0, ty), (min(x0 + w, 638), ty + 24), col, -1)
        items.append(((x0 + 6, ty + 12), txt, 17, True, (255, 255, 255), 'lm'))
    cv2.rectangle(img, (0, 0), (640, 40), (0, 0, 0), -1)
    items.append(((16, 20), 'RGB · objects named zero-shot (CLIP)', 22, True, CYAN, 'lm'))
    return _text(img, items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder')
    ap.add_argument('bursts', nargs='+')
    ap.add_argument('--frame', type=int, default=4)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for b in a.bursts:
        f = sorted(glob.glob(os.path.join(a.folder, 'dataset', '**', f'*{b}_*_rgb.png'), recursive=True))
        f = f[min(a.frame, len(f) - 1)]
        cp = os.path.basename(os.path.dirname(f))
        bgr = cv2.imread(f)
        depth = cv2.imread(f.replace('_rgb.png', '_depth.png'), cv2.IMREAD_UNCHANGED)
        ppl = persons(bgr)
        res = analyze(depth, [(x0 - RGB_OFFSET[0], y0 - RGB_OFFSET[1], x1 - RGB_OFFSET[0], y1 - RGB_OFFSET[1])
                              for x0, y0, x1, y1, _ in ppl])
        names = name_blobs(bgr, res['blobs'])
        d_img, c_img = render(bgr, depth, res, ppl, names)
        hz = res['hazard']
        panels = np.hstack([rgb_panel(bgr, ppl, names, hz), d_img, c_img])
        canvas = np.full((480 + 170, 1920, 3), (16, 12, 10), np.uint8)
        canvas[90:570] = panels
        top = 'PATH BLOCKED' if hz else 'PATH CLEAR'
        what = ', '.join(label_text(n).replace('looks like: ', '') for n in names) or 'nothing in the path'
        items = [((30, 45), f'{cp}  ·  {top}', 40, True, RED if hz else GREEN, 'lm'),
                 ((1890, 32), f'free walking width {res["free_width_m"]:.2f} m  (OSHA 1910.37 minimum 0.71 m)', 22, False,
                  (230, 230, 230), 'rm'),
                 ((1890, 62), f'in the path: {what}' + (f'  ·  nearest {res["nearest_m"]:.2f} m' if res['nearest_m'] else ''),
                  22, False, (230, 230, 230), 'rm'),
                 ((30, 600), 'Decision: depth point cloud → floor plane (RANSAC) → low-level pathway box (5–60 cm) → walls/cabinets '
                  'removed (vertical planes) → can a person still pass (≥ 0.71 m)?', 19, False, (200, 200, 200), 'lm'),
                 ((30, 630), 'Names: CLIP ViT-B/32, zero-shot (never trained on our objects); "unknown object" below 30 %. '
                  'People: COCO YOLO, counted as normal.', 19, False, (160, 160, 160), 'lm')]
        canvas = _text(canvas, items)
        out = os.path.join(a.out, f'scene_{cp}_{b}.png')
        cv2.imwrite(out, canvas)
        print(out, '| names:', [(n[0], round(n[1], 2)) for n in names], '| hazard', hz, '| free', res['free_width_m'])


if __name__ == '__main__':
    main()
