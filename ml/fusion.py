#!/usr/bin/env python3
"""Fusion model: learn how to combine depth geometry and the CNN scores. Train on one day, test on a new day.

    python3 ml/fusion.py <train dataset> <test folder> --labels labels.csv --live <live_hazard work dir>

Per frame, 6 inputs:
  geometry (ml/pathway.py, no training): OSHA path blocked (0/1), free walking width (m), obstacle area in
    the path (m2), and the depth keep-clear rule with the per-frame floor (0/1);
  CNN (ml/anomaly_eval.py): classifier probability p and combined classifier + anomaly score s.
For the training frames, p and s are OUT-OF-FOLD (each burst scored by models trained without it,
results/anomaly_per_frame.csv), so the fusion learns how reliable they are on unseen bursts. For the test
day, p and s come from the final model (ml/live_hazard.py predictions.csv).
Model: logistic regression on standardised inputs (class-balanced; C by grouped CV over training bursts);
its weights show how much each input is trusted. A shallow decision tree is fitted the same way for
comparison. Burst decision = majority vote of its frames.
"""
import argparse
import collections
import csv
import glob
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare_new_day import scores  # noqa: E402
from loso_eval import features  # noqa: E402
from pathway import analyze  # noqa: E402

sys.path.insert(0, os.path.join(HERE, '..', 'src', 'ame505_bringup'))
from ame505_bringup.keep_clear import load_config  # noqa: E402

NAMES = ['path blocked (OSHA)', 'free width (m)', 'obstacle area (m2)', 'depth rule', 'CNN classifier p',
         'CNN + anomaly s']


def geometry(root, rows, cache):
    if os.path.exists(cache):
        z = np.load(cache)
        if len(z['g']) == len(rows):
            return z['g']
    try:
        from hazard_viz import persons
        from cutpaste import RGB_OFFSET
    except Exception:  # noqa: BLE001
        persons = None
    G = []
    for i, r in enumerate(rows):
        d = cv2.imread(os.path.join(root, r['file_depth']), cv2.IMREAD_UNCHANGED)
        ppl = []
        if persons:
            bgr = cv2.imread(os.path.join(root, r['file_rgb']))
            ppl = [(x0 - RGB_OFFSET[0], y0 - RGB_OFFSET[1], x1 - RGB_OFFSET[0], y1 - RGB_OFFSET[1])
                   for x0, y0, x1, y1, _ in persons(bgr)]
        res = analyze(d, ppl)
        G.append([float(res['hazard']), res['free_width_m'], res['area_m2']])
        if i % 500 == 0:
            print(f'  geometry {i}/{len(rows)}', flush=True)
    G = np.asarray(G, np.float32)
    np.savez_compressed(cache, g=G)
    return G


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('train')
    ap.add_argument('test')
    ap.add_argument('--labels', required=True)
    ap.add_argument('--live', required=True, help='ml/live_hazard.py --work folder for the test day (predictions.csv per burst)')
    ap.add_argument('--config', default=os.path.join(HERE, '..', 'src', 'ame505_bringup', 'config', 'inspection.yaml'))
    ap.add_argument('--out', default='fusion.md')
    ap.add_argument('--save', help='write the logistic-regression fusion model here (pickle) for ml/live_hazard.py')
    ap.add_argument('--old-labels', action='store_true', help='keep the open door as a hazard (pre-OSHA definition)')
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier, export_text
    cfg = load_config(a.config)
    # ---- training day(s): out-of-fold CNN scores + geometry
    tr = list(csv.DictReader(open(os.path.join(a.train, 'splits.csv'))))
    # team definition (OSHA 1910.37): hazard = the walking path or a doorway is obstructed; an open door
    # leaves the path clear, so the Nov 25 'open_door' burst counts as normal (--old-labels keeps the old label)
    ytr = np.array([0 if (r['scene'] == 'normal' or (r['hazard'] == 'open_door' and not a.old_labels)) else 1 for r in tr])
    gtr = np.array([f'{r["session"]}|{r["checkpoint"]}|{r["hazard"]}' for r in tr])
    oof = {r['file_rgb']: r for r in csv.DictReader(open(os.path.join(a.train, 'results', 'anomaly_per_frame.csv')))}
    Ftr = features(a.train, tr, cfg)
    Gtr = geometry(a.train, tr, os.path.join(a.train, 'results', 'geometry.npz'))
    Xtr = np.column_stack([Gtr, Ftr['rule_auto'], [float(oof[r['file_rgb']]['p_classifier']) for r in tr],
                           [float(oof[r['file_rgb']]['combined']) for r in tr]])
    # ---- test day
    lab = {r['burst']: r['label'].strip() for r in csv.DictReader(open(a.labels))}
    ds = os.path.join(a.test, 'dataset')
    groups = collections.OrderedDict()
    for r in csv.DictReader(open(os.path.join(ds, 'index.csv'))):
        groups.setdefault(r['file_rgb'].rsplit('_', 2)[0], []).append(r)
    te, gte, P = [], [], {}
    for tag, rs in groups.items():
        b = tag.split('/')[-1]
        if len(rs) >= 5 and lab.get(b) in ('hazard', 'normal'):
            te += rs
            gte += [b] * len(rs)
            for x in csv.DictReader(open(os.path.join(a.live, tag, 'predictions.csv'))):
                P[os.path.basename(x['file_rgb'])] = x
    gte = np.array(gte)
    yte = np.array([1 if lab[b] == 'hazard' else 0 for b in gte])
    Fte = features(ds, te, cfg)
    Gte = geometry(ds, te, os.path.join(ds, 'results', 'geometry.npz'))
    Xte = np.column_stack([Gte, Fte['rule_auto'], [float(P[os.path.basename(r['file_rgb'])]['classifier']) for r in te],
                           [float(P[os.path.basename(r['file_rgb'])]['confidence']) for r in te]])
    bursts = list(dict.fromkeys(gte))
    yb = np.array([1 if lab[b] == 'hazard' else 0 for b in bursts])
    vote = lambda p: np.array([int(p[gte == b].mean() > 0.5) for b in bursts])  # noqa: E731
    lines = ['| Fusion model (trained on 2026-11-24/25 only) | Burst accuracy | Precision | Recall | F1 | False alarms | Frame accuracy |',
             '|---|---|---|---|---|---|---|']
    out = {}
    for name, est, grid in (('Logistic regression', make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=2000)),
                             {'logisticregression__C': [0.01, 0.1, 1.0, 10.0]}),
                            ('Decision tree', DecisionTreeClassifier(class_weight='balanced', random_state=0),
                             {'max_depth': [1, 2, 3, 4]})):
        gs = GridSearchCV(est, grid, cv=GroupKFold(5), scoring='balanced_accuracy').fit(Xtr, ytr, groups=gtr)
        p = gs.predict(Xte)
        sb, sf = scores(yb, vote(p)), scores(yte, p)
        out[name] = (gs, vote(p))
        lines.append(f'| {name} ({str(gs.best_params_).replace(chr(39), "")}) | {sb["accuracy"]:.2f} | {sb["precision"]:.2f} | '
                     f'{sb["recall"]:.2f} | {sb["f1"]:.2f} | {sb["false_alarm"]:.2f} | {sf["accuracy"]:.2f} |')
    if a.save:
        import pickle
        pickle.dump({'model': out['Logistic regression'][0].best_estimator_, 'inputs': NAMES,
                     'trained_on': 'merged 2026-11-24/25 bursts, OSHA labels'}, open(a.save, 'wb'))
    lr = out['Logistic regression'][0].best_estimator_[-1]
    w = '\n'.join(f'  {n:22s} {c:+.2f}' for n, c in sorted(zip(NAMES, lr.coef_[0]), key=lambda t: -abs(t[1])))
    tree = export_text(out['Decision tree'][0].best_estimator_, feature_names=NAMES)
    per = '\n'.join(f'  {b}: label {lab[b]:6s} -> {"hazard" if v else "normal"}' for b, v in zip(bursts, out['Logistic regression'][1]))
    txt = '\n'.join(lines) + (f'\n\nTest: {len(bursts)} bursts of the new day ({yb.sum()} hazard / {len(yb) - yb.sum()} normal), '
                              f'{len(yte)} frames.\n\nLogistic-regression weights (standardised inputs; larger = more trusted):\n{w}\n\n'
                              f'Decision tree:\n{tree}\nPer burst (logistic regression):\n{per}\n')
    open(a.out, 'w').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
