#!/usr/bin/env python3
"""Which method generalises to a NEW day? Train on one dataset, test once on another (never seen).

    python3 ml/compare_new_day.py <train dataset> <test folder> --labels labels.csv [--pathway pathway_results.csv]

Train: the merged Nov 24/25 bursts (splits.csv, ml/merge_datasets.py). Test: a later inspection run
(<test folder>/dataset/index.csv, e.g. the 2026-11-30 patrol with objects never used in development),
labelled per burst in labels.csv (columns burst, label = hazard / normal).

Features (same code as ml/loso_eval.py): frozen ImageNet ResNet-18 of the colour image and of the HHA depth
image (CNN, 1,024 values), and HOG + HSV colour histogram (classical, 1,092 values).
Models: logistic regression, k-nearest neighbours, decision tree, SVM (RBF), random forest; classical
features go through standardisation + PCA (95 % variance) first. Hyperparameters are chosen by grouped
cross-validation over the TRAINING bursts only (GroupKFold, groups = bursts, balanced accuracy); the test
day is used once. Frame decisions are combined per burst by majority vote (as on the robot).
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from loso_eval import features  # noqa: E402

sys.path.insert(0, os.path.join(HERE, '..', 'src', 'ame505_bringup'))
from ame505_bringup.keep_clear import load_config  # noqa: E402


def model_grid():
    from sklearn.decomposition import PCA
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    return {
        'Logistic regression': (lambda pca: make_pipeline(StandardScaler(), *pca, LogisticRegression(max_iter=3000, class_weight='balanced')),
                                {'logisticregression__C': [0.01, 0.1, 1.0]}),
        'kNN': (lambda pca: make_pipeline(StandardScaler(), *pca, KNeighborsClassifier()),
                {'kneighborsclassifier__n_neighbors': [5, 15, 31]}),
        'Decision tree': (lambda pca: make_pipeline(StandardScaler(), *pca, DecisionTreeClassifier(class_weight='balanced', random_state=0)),
                          {'decisiontreeclassifier__max_depth': [3, 6, 12]}),
        'SVM (RBF)': (lambda pca: make_pipeline(StandardScaler(), *pca, SVC(class_weight='balanced')),
                      {'svc__C': [0.1, 1.0, 10.0]}),
        'Random forest': (lambda pca: make_pipeline(StandardScaler(), *pca, RandomForestClassifier(300, class_weight='balanced', n_jobs=-1, random_state=0)),
                          {'randomforestclassifier__max_depth': [6, 12, None]}),
    }, PCA


def scores(y, p):
    tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
    fn, tn = int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    n = tp + fp + fn + tn
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {'accuracy': (tp + tn) / n, 'precision': prec, 'recall': rec,
            'f1': 2 * prec * rec / max(prec + rec, 1e-9), 'false_alarm': fp / max(fp + tn, 1),
            'balanced_acc': 0.5 * (rec + tn / max(fp + tn, 1))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('train')
    ap.add_argument('test')
    ap.add_argument('--labels', required=True)
    ap.add_argument('--pathway', help='per-burst results of ml/pathway.py on the test folder (reference row)')
    ap.add_argument('--deployed', help='folder of result.json from ml/live_hazard.py on the test folder (reference row)')
    ap.add_argument('--config', default=os.path.join(HERE, '..', 'src', 'ame505_bringup', 'config', 'inspection.yaml'))
    ap.add_argument('--out', default='compare_new_day.md')
    a = ap.parse_args()
    from sklearn.model_selection import GridSearchCV, GroupKFold
    cfg = load_config(a.config)
    tr_rows = list(csv.DictReader(open(os.path.join(a.train, 'splits.csv'))))
    ytr = np.array([0 if r['scene'] == 'normal' else 1 for r in tr_rows])
    gtr = np.array([f'{r["session"]}|{r["checkpoint"]}|{r["hazard"]}' for r in tr_rows])
    Ftr = features(a.train, tr_rows, cfg)
    lab = {r['burst']: r['label'].strip() for r in csv.DictReader(open(a.labels))}
    ds = os.path.join(a.test, 'dataset')
    all_rows = list(csv.DictReader(open(os.path.join(ds, 'index.csv'))))
    groups = collections.OrderedDict()
    for r in all_rows:
        groups.setdefault(r['file_rgb'].rsplit('_', 2)[0], []).append(r)
    te_rows, gte = [], []
    for tag, rs in groups.items():
        b = tag.split('/')[-1]
        if len(rs) >= 5 and lab.get(b) in ('hazard', 'normal'):
            te_rows += rs
            gte += [b] * len(rs)
    gte = np.array(gte)
    yte = np.array([1 if lab[b] == 'hazard' else 0 for b in gte])
    Fte = features(ds, te_rows, cfg)
    bursts = list(dict.fromkeys(gte))
    yb = np.array([1 if lab[b] == 'hazard' else 0 for b in bursts])
    print(f'train: {len(ytr)} frames, {len(set(gtr))} bursts · test (new day): {len(yte)} frames, {len(bursts)} bursts '
          f'({yb.sum()} hazard, {len(yb) - yb.sum()} normal)', flush=True)

    def burst_vote(pred):
        return np.array([int(pred[gte == b].mean() > 0.5) for b in bursts])

    rows_out = []
    grid, PCA = model_grid()
    feats = {'CNN (ResNet-18 colour + HHA depth)': (np.hstack([Ftr['rgb'], Ftr['hha']]), np.hstack([Fte['rgb'], Fte['hha']]), False),
             'Classical (HOG + colour histogram, PCA)': (Ftr['hog'], Fte['hog'], True)}
    for fname, (Xtr, Xte, use_pca) in feats.items():
        for mname, (make, params) in grid.items():
            pca = [PCA(0.95, random_state=0)] if use_pca else []
            gs = GridSearchCV(make(pca), params, cv=GroupKFold(5), scoring='balanced_accuracy', n_jobs=-1)
            gs.fit(Xtr, ytr, groups=gtr)
            p = gs.predict(Xte)
            sb, sf = scores(yb, burst_vote(p)), scores(yte, p)
            rows_out.append((fname, mname, str(gs.best_params_).replace("'", ''), sb, sf, round(gs.best_score_, 3)))
            print(f'{fname[:9]} {mname:20s} burst acc {sb["accuracy"]:.3f} prec {sb["precision"]:.3f} rec {sb["recall"]:.3f} '
                  f'FA {sb["false_alarm"]:.3f} | frame acc {sf["accuracy"]:.3f} | CV {gs.best_score_:.3f}', flush=True)
    # reference rows
    ref = []
    rb = np.array([0 if r['scene'] == 'normal' else 1 for r in tr_rows])  # noqa: F841
    for key, name in (('rule_fixed', 'Depth keep-clear rule (fixed camera)'), ('rule_auto', 'Depth keep-clear rule (per-frame floor)')):
        p = np.asarray(Fte[key])
        ref.append(('No training', name, '', scores(yb, burst_vote(p)), scores(yte, p), None))
    if a.deployed:
        dec = {}
        fr = []
        for f in os.listdir(a.deployed):
            pass
        import glob
        for f in glob.glob(os.path.join(a.deployed, '**', 'result.json'), recursive=True):
            j = json.load(open(f))
            dec[os.path.basename(os.path.dirname(f))] = j
        pb = np.array([int(dec[b]['decision'] == 'hazard') for b in bursts])
        pf = np.concatenate([[f['hz'] for f in dec[b]['frames']] for b in bursts])
        yf = np.concatenate([[yb[i]] * len(dec[b]['frames']) for i, b in enumerate(bursts)])
        ref.append(('CNN', 'Deployed: CNN + checkpoint anomaly score', 'τ for 0.90 recall', scores(yb, pb), scores(yf, pf), None))
    if a.pathway:
        pw = {r['burst']: r['decision'] for r in csv.DictReader(open(a.pathway))}
        pb = np.array([int(pw[b] == 'hazard') for b in bursts])
        ref.append(('No training*', 'OSHA pathway rule (depth + 3D)', 'settings set on this day', scores(yb, pb), None, None))
    lines = ['| Features | Model | Hyperparameters (chosen on training bursts) | Burst accuracy | Precision | Recall | F1 | False alarms | Frame accuracy |',
             '|---|---|---|---|---|---|---|---|---|']
    for fname, mname, hp, sb, sf, cv in rows_out + ref:
        lines.append(f'| {fname} | {mname} | {hp} | {sb["accuracy"]:.2f} | {sb["precision"]:.2f} | {sb["recall"]:.2f} | '
                     f'{sb["f1"]:.2f} | {sb["false_alarm"]:.2f} | {sf["accuracy"]:.2f} |' if sf else
                     f'| {fname} | {mname} | {hp} | {sb["accuracy"]:.2f} | {sb["precision"]:.2f} | {sb["recall"]:.2f} | '
                     f'{sb["f1"]:.2f} | {sb["false_alarm"]:.2f} | – |')
    always = scores(yb, np.ones_like(yb))
    lines.append(f'| – | Always "hazard" (baseline) | | {always["accuracy"]:.2f} | {always["precision"]:.2f} | 1.00 | '
                 f'{always["f1"]:.2f} | 1.00 | – |')
    note = (f'\nTrained on {len(set(gtr))} bursts of 2026-11-24/25 ({len(ytr)} frames); tested once on {len(bursts)} bursts of the '
            f'new day ({len(yte)} frames, {yb.sum()} hazard / {len(yb) - yb.sum()} normal). Burst = majority vote of its frames.')
    open(a.out, 'w').write('\n'.join(lines) + note + '\n')
    print('\n' + '\n'.join(lines) + note)


if __name__ == '__main__':
    main()
