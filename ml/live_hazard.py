#!/usr/bin/env python3
"""Live hazard check for the robot: every new burst is scored on the laptop and the result appears in the
dashboard's "Inspection results" card (no change to the robot software).

    python3 ml/live_hazard.py --robot ubuntu@<robot-ip> --model classifier_anomaly.pkl [--say]

Loop: watch $AME505_DATA/dataset/index.csv on the robot over SSH. When new rows stop arriving for --settle
seconds (the "Burst here" burst is finished), copy those frames to the laptop, run ml/predict.py (ResNet-18
colour + HHA features -> classifier + anomaly score -> burst vote), print the decision in large letters,
and append a row to $AME505_DATA/inspections/index.csv on the robot (same columns as the depth-rule
inspection node). Next to it, inspections/<date>/<time>_<cp>_hazard_{rgb,depth,cloud}.jpg and .json: the
RGB + SPADE view, the depth view, the 3D point-cloud detection and the per-frame scores, which the
dashboard's "Hazard detection" panel shows with graphs.

Test without a robot: --robot local --data <folder that has dataset/index.csv>.
Needs: SSH key login to the robot (ssh-copy-id), rsync, and the Python packages of ml/predict.py.
"""
import argparse
import csv
import io
import json
import os
import pickle
import shlex
import subprocess
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hazard_viz import make_assets, pick_frame  # noqa: E402
FIELDS = ['time', 'checkpoint', 'result', 'area_m2', 'points', 'nearest_m', 'valid_pct', 'file_rgb', 'file_depth']
APPEND = r'''
import csv, os, sys, time
root, row = sys.argv[1], dict(zip(sys.argv[2::2], sys.argv[3::2]))
FIELDS = %r
index = os.path.join(root, 'inspections', 'index.csv')
os.makedirs(os.path.dirname(index), exist_ok=True)
new = not os.path.exists(index)
if not new:
    with open(index, newline='') as f:
        head = next(csv.reader(f), None)
    FIELDS = head or FIELDS
with open(index, 'a', newline='') as f:
    w = csv.DictWriter(f, FIELDS, extrasaction='ignore')
    if new:
        w.writeheader()
    w.writerow({k: row.get(k, '') for k in FIELDS})
''' % FIELDS


class Robot:
    def __init__(self, host, data):
        self.host, self.data = host, data.rstrip('/')
        self.ssh = ['ssh', '-o', 'ControlMaster=auto', '-o', 'ControlPath=/tmp/ame505-%r@%h:%p',
                    '-o', 'ControlPersist=600', '-o', 'ConnectTimeout=5', host]

    def run(self, cmd, stdin=None):
        args = ['bash', '-c', cmd] if self.host == 'local' else self.ssh + [cmd]
        return subprocess.run(args, input=stdin, capture_output=True, text=True, timeout=60)

    def pull(self, rel_files, dest):
        os.makedirs(dest, exist_ok=True)
        src = f'{self.data}/dataset/' if self.host == 'local' else f'{self.host}:{self.data}/dataset/'
        cmd = ['rsync', '-a', '--files-from=-', src, dest]
        if self.host != 'local':
            cmd[1:1] = ['-e', ' '.join(shlex.quote(x) for x in self.ssh[:-1])]
        subprocess.run(cmd, input='\n'.join(rel_files), text=True, check=True, timeout=120)

    def push(self, local, rel):
        dst = f'{self.data}/{rel}'
        self.run(f'mkdir -p {shlex.quote(os.path.dirname(dst))}')
        if self.host == 'local':
            subprocess.run(['cp', local, dst], check=True)
        else:
            subprocess.run(['scp', '-q', '-o', 'ControlPath=/tmp/ame505-%r@%h:%p', local, f'{self.host}:{dst}'],
                           check=True, timeout=60)

    def append_row(self, row):
        args = [self.data] + [x for kv in row.items() for x in (kv[0], str(kv[1]))]
        cmd = 'python3 - ' + ' '.join(shlex.quote(a) for a in args)
        r = self.run(cmd, stdin=APPEND)
        if r.returncode:
            raise RuntimeError(r.stderr.strip())


def banner(text, hazard):
    col = '\033[41;97;1m' if hazard else '\033[42;30;1m'
    line = ' ' * 64
    print(f'\n{col}{line}\033[0m\n{col}{text.center(64)}\033[0m\n{col}{line}\033[0m\n', flush=True)


def summary_image(frames, decision, cp, share, n, out):
    img = cv2.imread(frames[len(frames) // 2])
    img = cv2.resize(img, (640, 480))
    col = (0, 0, 200) if decision == 'hazard' else (40, 150, 40)
    cv2.rectangle(img, (0, 0), (640, 64), col, -1)
    cv2.putText(img, f'{cp}: {decision.upper()}', (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
    cv2.putText(img, f'{100 * share:.0f}% of {n} frames above threshold', (14, 470), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)
    cv2.imwrite(out, img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--robot', required=True, help='user@robot-ip, or "local" to test with a folder')
    ap.add_argument('--data', default='/home/ubuntu/share/tmp/ame505_data', help='AME505_DATA on the robot')
    ap.add_argument('--model', required=True, help='classifier_anomaly.pkl from ml/anomaly_eval.py --save-final')
    ap.add_argument('--work', default=os.path.expanduser('~/ame505_work/live'))
    ap.add_argument('--settle', type=float, default=4.0, help='seconds without new rows = burst finished')
    ap.add_argument('--min-frames', type=int, default=5)
    ap.add_argument('--say', action='store_true', help='speak the result (macOS)')
    ap.add_argument('--from-start', action='store_true', help='also score bursts already on the robot')
    ap.add_argument('--fusion', help='fusion model from ml/fusion.py --save (decision = OSHA pathway + CNN)')
    ap.add_argument('--bank', help='patch_bank.npz from ml/where.py build (default: next to the model)')
    a = ap.parse_args()
    from where import Net, load_bank
    NET[0] = Net()
    BANK[0] = load_bank(a.bank or os.path.join(os.path.dirname(os.path.abspath(a.model)), 'patch_bank.npz'))
    THR[0] = float(pickle.load(open(a.model, 'rb'))['threshold'])
    if a.fusion:
        FUSION[0] = pickle.load(open(a.fusion, 'rb'))
    rb = Robot(a.robot, a.data)
    index = f'{a.data}/dataset/index.csv'

    def nlines():
        r = rb.run(f'wc -l < {shlex.quote(index)} 2>/dev/null || echo 0')
        return int((r.stdout.strip() or '0').split()[0])

    seen = 1 if a.from_start else nlines()
    print(f'Watching {a.robot}:{index} ({max(seen - 1, 0)} frames already there). Press "Burst here" on the dashboard.',
          flush=True)
    last_n, last_change = seen, time.time()
    while True:
        try:
            n = nlines()
        except Exception as e:  # noqa: BLE001
            print('robot not reachable:', e, flush=True)
            time.sleep(3)
            continue
        if n != last_n:
            last_n, last_change = n, time.time()
            print(f'  burst in progress: {n - seen} new frames', flush=True)
        if n > seen and time.time() - last_change >= a.settle:
            text = rb.run(f'head -1 {shlex.quote(index)}; tail -n +{seen + 1} {shlex.quote(index)}').stdout
            rows = list(csv.DictReader(io.StringIO(text)))
            seen = n
            groups = {}
            for r in rows:
                groups.setdefault(r['file_rgb'].rsplit('_', 2)[0], []).append(r)
            for tag, rs in groups.items():
                if len(rs) < a.min_frames:
                    continue
                process(rb, a, tag, rs)
        time.sleep(1.0)


def process(rb, a, tag, rs):
    cp = rs[0]['checkpoint']
    dest = os.path.join(a.work, tag)
    t0 = time.time()
    rb.pull([r['file_rgb'] for r in rs] + [r['file_depth'] for r in rs], dest)
    out = os.path.join(dest, 'predictions.csv')
    p = subprocess.run([sys.executable, os.path.join(HERE, 'predict.py'), a.model, dest, '--out', out],
                       capture_output=True, text=True)
    if p.returncode or not os.path.exists(out):
        print('predict.py failed:', p.stderr[-800:], flush=True)
        return
    preds = list(csv.DictReader(open(out)))
    from pathway import analyze, label_text, name_blobs, render
    from showcase import rgb_panel
    from hazard_viz import persons
    from cutpaste import RGB_OFFSET
    sys.path.insert(0, os.path.join(HERE, '..', 'src', 'ame505_bringup'))
    from ame505_bringup.keep_clear import check, load_config
    cfg = load_config(os.path.join(HERE, '..', 'src', 'ame505_bringup', 'config', 'inspection.yaml'))
    # 1. per frame: OSHA pathway geometry (+ depth rule) and the CNN scores
    feats, pw = [], []
    for x in preds:
        d = cv2.imread(x['file_rgb'].replace('_rgb.png', '_depth.png'), cv2.IMREAD_UNCHANGED)
        ppl = persons(cv2.imread(x['file_rgb']))
        res = analyze(d, [(x0 - RGB_OFFSET[0], y0 - RGB_OFFSET[1], x1 - RGB_OFFSET[0], y1 - RGB_OFFSET[1]) for x0, y0, x1, y1, _ in ppl])
        fl = res['floor']
        rule = check(d, cfg.get('zone') or {}, {'pitch_deg': fl['pitch_deg'], 'height': fl['height_m']}, cfg.get('min_area_m2', 0.01))
        feats.append([float(res['hazard']), res['free_width_m'], res['area_m2'], float(rule['hazard']),
                      float(x['classifier']), float(x['confidence'])])
        pw.append(res)
    # 2. decision per frame: fusion model if given, else the CNN + anomaly model; burst = majority vote
    if FUSION[0] is not None:
        score = FUSION[0]['model'].predict_proba(np.asarray(feats))[:, 1]
        thr, by = 0.5, 'fusion: OSHA pathway geometry + CNN scores (logistic regression)'
    else:
        score = np.array([float(x['confidence']) for x in preds])
        thr, by = THR[0], 'CNN + checkpoint anomaly score'
    hz = score >= thr
    share = float(np.mean(hz))
    decision = 'hazard' if share > 0.5 else 'normal'
    clf = float(np.median([float(x['classifier']) for x in preds]))
    fw = float(np.median([r['free_width_m'] for r in pw]))
    banner(f'{cp}: {decision.upper()}  ({100 * share:.0f} % of {len(preds)} frames · free width {fw:.2f} m)', decision == 'hazard')
    stamp_of = {os.path.basename(r['file_rgb']): float(r['stamp'] or 0) for r in rs}
    t_first = min(stamp_of.values()) if stamp_of else 0
    frames = sorted(({'t': round(stamp_of.get(os.path.basename(x['file_rgb']), 0) - t_first, 2),
                      'p': float(x['classifier']), 'a': float(x['anomaly']), 's': float(sc), 'hz': int(h)}
                     for x, sc, h in zip(preds, score, hz)), key=lambda f: f['t'])
    n_flag = int(hz.sum())
    persistence = ('stationary: present in almost every frame' if share > 0.8 else
                   'mostly present' if share > 0.5 else
                   'transient: seen in a few frames only (moving?)' if share > 0.1 else 'nothing unusual')
    # 3. views from the straight photo (all photos of a positions=1 burst are straight; take the middle one)
    mid = len(preds) // 2
    rgb_path = preds[mid]['file_rgb']
    bgr = cv2.imread(rgb_path)
    depth = cv2.imread(rgb_path.replace('_rgb.png', '_depth.png'), cv2.IMREAD_UNCHANGED)
    ppl = persons(bgr)
    res = pw[mid]
    names = name_blobs(bgr, res['blobs']) if decision == 'hazard' else []
    dimg, cimg = render(bgr, depth, res, ppl, names)
    imgs = {'rgb': rgb_panel(bgr, ppl, names, decision == 'hazard'), 'depth': dimg, 'cloud': cimg}
    near = [r['nearest_m'] for r in pw if r['nearest_m']]
    tall = max([b['height_m'] for b in res['blobs']] or [0])
    stamp = time.strftime('%H%M%S')
    base = f'{time.strftime("%Y%m%d")}/{stamp}_{cp}_hazard'
    info = {'checkpoint': cp, 'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'decision': decision, 'share': round(share, 3),
            'n': len(preds), 'n_flagged': n_flag, 'threshold': float(thr), 'duration_s': frames[-1]['t'] if frames else 0,
            'classifier_median': round(clf, 3), 'persistence': persistence, 'frames': frames,
            'object': ({'size_m': [round(res['area_m2'], 2), 0.0, round(tall, 2)], 'dist_m': float(np.median(near))}
                       if near and decision == 'hazard' else None),
            'floor': {'pitch_deg': round(res['floor']['pitch_deg'], 1), 'height_m': round(res['floor']['height_m'], 3)},
            'free_width_m': round(fw, 2), 'osha_min_m': 0.71, 'names': [label_text(n) for n in names],
            'path_blocked_frames': int(sum(r['hazard'] for r in pw)), 'decided_by': by,
            'where': 'OSHA pathway in the RGB-D point cloud (floor fit, low band, walls removed); names: CLIP zero-shot'}
    geo = info
    for k, im in imgs.items():
        cv2.imwrite(os.path.join(dest, f'view_{k}.jpg'), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
    json.dump(info, open(os.path.join(dest, 'result.json'), 'w'))
    print(f'  {persistence}; object {geo["object"]}; scored in {time.time() - t0:.1f} s', flush=True)
    try:
        for k in imgs:
            rb.push(os.path.join(dest, f'view_{k}.jpg'), f'inspections/{base}_{k}.jpg')
        rb.push(os.path.join(dest, 'result.json'), f'inspections/{base}.json')
        rb.append_row({'time': info['time'], 'checkpoint': cp, 'result': decision, 'area_m2': '',
                       'points': len(preds), 'nearest_m': (geo['object'] or {}).get('dist_m', ''), 'valid_pct': '',
                       'file_rgb': f'{base}_rgb.jpg', 'file_depth': f'{base}_depth.jpg'})
        print('  -> dashboard "Hazard detection" updated', flush=True)
    except Exception as e:  # noqa: BLE001
        print('  could not write the result to the robot:', e, flush=True)
    if a.say:
        subprocess.run(['say', f'{cp.replace("_", " ")}: {decision}'])


NET, BANK, THR, FUSION = [None], [None], [None], [None]


if __name__ == '__main__':
    main()
