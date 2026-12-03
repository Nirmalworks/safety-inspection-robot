#!/usr/bin/env python3
"""Presentation sheets: one row per burst = RGB (named objects) | RealSense-style depth with the path | 3D scene,
plus the decision. Always the STRAIGHT photo (position 1 of the burst; nudged photos are not used).

    python3 ml/pathway_sheet.py <folder with dataset/index.csv> --out DIR [--rows 4] [--bursts id id ...]
"""
import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cutpaste import RGB_OFFSET  # noqa: E402
from hazard_viz import GREEN, RED, _text, persons  # noqa: E402
from pathway import analyze, bursts_of, label_text, name_blobs, render, spot_frames  # noqa: E402
from showcase import rgb_panel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder')
    ap.add_argument('--out', required=True)
    ap.add_argument('--rows', type=int, default=4)
    ap.add_argument('--bursts', nargs='*')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows_img, page = [], 1
    items = list(bursts_of(a.folder).items())
    for n, (tag, rows) in enumerate(items):
        b = tag.split('/')[-1]
        if (a.bursts and not any(b.endswith(x) for x in a.bursts)) or len(rows) < 5:
            continue
        r = spot_frames(rows)
        r = r[len(r) // 2]
        bgr = cv2.imread(os.path.join(a.folder, 'dataset', r['file_rgb']))
        d = cv2.imread(os.path.join(a.folder, 'dataset', r['file_depth']), cv2.IMREAD_UNCHANGED)
        ppl = persons(bgr)
        res = analyze(d, [(x0 - RGB_OFFSET[0], y0 - RGB_OFFSET[1], x1 - RGB_OFFSET[0], y1 - RGB_OFFSET[1]) for x0, y0, x1, y1, _ in ppl])
        names = name_blobs(bgr, res['blobs'])
        dimg, cimg = render(bgr, d, res, ppl, names)
        row = np.hstack([cv2.resize(x, (480, 360), interpolation=cv2.INTER_AREA) for x in (rgb_panel(bgr, ppl, names, res['hazard']), dimg, cimg)])
        info = np.full((360, 380, 3), (22, 17, 12), np.uint8)
        hz = res['hazard']
        what = '\n'.join(label_text(x).replace('looks like: ', '') for x in names) or 'nothing in the path'
        lines = [((20, 40), rows[0]['checkpoint'], 34, True, (240, 240, 240), 'lm'),
                 ((20, 95), 'PATH BLOCKED' if hz else 'PATH CLEAR', 34, True, RED if hz else GREEN, 'lm'),
                 ((20, 150), f'free width {res["free_width_m"]:.2f} m', 24, False, (230, 230, 230), 'lm'),
                 ((20, 180), 'OSHA minimum 0.71 m', 18, False, (150, 150, 150), 'lm')]
        lines += [((20, 225 + 28 * i), t, 20, True, (255, 210, 120), 'lm') for i, t in enumerate(what.split('\n')[:3])]
        lines.append(((20, 335), f'burst {b[-6:]} · straight photo', 15, False, (130, 130, 130), 'lm'))
        info = _text(info, lines)
        rows_img.append(np.hstack([info, row]))
        if len(rows_img) == a.rows or n == len(items) - 1:
            sheet = np.vstack([np.vstack([x, np.full((6, x.shape[1], 3), 0, np.uint8)]) for x in rows_img])
            out = os.path.join(a.out, f'pathway_sheet_{page:02d}.png')
            cv2.imwrite(out, sheet)
            print(out, flush=True)
            rows_img, page = [], page + 1
    if rows_img:
        sheet = np.vstack(rows_img)
        cv2.imwrite(os.path.join(a.out, f'pathway_sheet_{page:02d}.png'), sheet)


if __name__ == '__main__':
    main()
