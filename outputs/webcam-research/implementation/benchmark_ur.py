"""Reproducible preliminary RGB-only UR benchmark; recording-grouped, not subject-independent.

Uses official labels only, never the supplied depth-derived feature columns.
Downloads live separately in work/public-data/ur. The first 10 recordings per
class are fixed by acquisition_manifest.json before evaluating any model.
"""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / 'work/mplconfig'
CONFIG.mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(CONFIG)
os.environ.setdefault('OMP_NUM_THREADS', '2')
import argparse
import csv
import json
import re
import time
import zipfile
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, confusion_matrix

DATA = ROOT / 'work/public-data'
OUT = ROOT / 'outputs/webcam-research/results'
CACHE = ROOT / 'work/ur-pose-cache'
CONDITIONS = ['clean', 'dim', 'occluded', 'outage']


def get_labels():
    labels = {}
    for kind in ['falls', 'adls']:
        with (DATA / 'ur' / f'urfall-cam0-{kind}.csv').open() as f:
            for row in csv.reader(f):
                labels[(row[0], int(row[1]))] = int(row[2])
    return labels


def feature_per_frame(landmarks, height, width):
    if not landmarks:
        return np.full(10, np.nan), 0.0
    p = np.array([[v.x * width / height, v.y, v.visibility] for v in landmarks], float)
    selected = p[[11, 12, 23, 24, 25, 26, 27, 28]]
    shoulder, hip = p[[11, 12], :2].mean(0), p[[23, 24], :2].mean(0)
    vec = shoulder - hip
    torso = max(np.linalg.norm(vec), .02)
    angle = np.degrees(np.arctan2(abs(vec[0]), abs(vec[1]) + 1e-8))
    visible = selected[selected[:, 2] > .35, :2]
    if len(visible) < 2:
        return np.full(10, np.nan), 0.0
    body_w, body_h = np.ptp(visible, axis=0)
    quality = float(np.mean(p[[11, 12, 23, 24], 2]))
    f = [angle / 90, body_w / max(body_h, .03), torso, body_h,
         hip[0], hip[1], shoulder[0], shoulder[1],
         float(np.mean(p[[25, 26], 1])), float(np.mean(p[[27, 28], 1]))]
    return np.array(f), quality


def extract_record(path, condition, labels):
    record = path.name.replace('-cam0-rgb.zip', '')
    cache = CACHE / f'{record}-{condition}.npz'
    if cache.exists():
        return cache
    times = np.loadtxt(DATA / 'ur' / f'{record}-data.csv', delimiter=',')
    timestamps = {int(row[0]): float(row[1]) / 1000 for row in times}
    model = DATA / 'models/pose_landmarker_lite.task'
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1, min_pose_detection_confidence=.3,
        min_pose_presence_confidence=.3, min_tracking_confidence=.3)
    features, qualities, frame_ids, ts, ys = [], [], [], [], []
    tic = time.perf_counter()
    # Model state is reset for every recording and degradation condition.
    with zipfile.ZipFile(path) as archive, vision.PoseLandmarker.create_from_options(options) as detector:
        names = sorted(n for n in archive.namelist() if n.lower().endswith('.png'))
        for name in names[::3]:
            frame_id = int(re.search(r'-(\d+)\.png$', name)[1])
            timestamp = timestamps.get(frame_id)
            if timestamp is None or (record, frame_id) not in labels:
                continue
            image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('Image decode failed: ' + name)
            h, w = image.shape[:2]
            if condition == 'dim':
                image = np.uint8(image.astype(float) * .15)
            elif condition == 'occluded':
                image[int(h * .25):int(h * .65), int(w * .30):int(w * .75)] = 0
            elif condition == 'outage' and 2 <= timestamp < 4:
                features.append(np.full(10, np.nan)); qualities.append(0.)
                frame_ids.append(frame_id); ts.append(timestamp)
                ys.append(int(labels[(record, frame_id)] >= 0 and record.startswith('fall')))
                continue
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                               int(round(timestamp * 1000)))
            f, q = feature_per_frame(result.pose_landmarks[0] if result.pose_landmarks else None, h, w)
            features.append(f); qualities.append(q); frame_ids.append(frame_id); ts.append(timestamp)
            ys.append(int(labels[(record, frame_id)] >= 0 and record.startswith('fall')))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, features=features, quality=qualities, frame=frame_ids,
                        time=ts, label=ys, extraction_seconds=time.perf_counter() - tic)
    print(json.dumps({'extracted': record, 'condition': condition, 'frames': len(ts),
                      'pose_coverage': float(np.mean(np.array(qualities) >= .5)),
                      'seconds': round(time.perf_counter() - tic, 2)}), flush=True)
    return cache


def aggregate(record, condition):
    arr = np.load(CACHE / f'{record}-{condition}.npz')
    t, f, q, y = (arr[k] for k in ['time', 'features', 'quality', 'label'])
    rows = []
    onset = float(t[np.flatnonzero(y)[0]]) if np.any(y) else None
    # 1.5-second causal windows, updated every .5 seconds.
    for end in np.arange(1.5, t[-1] + .001, .5):
        mask = (t > end - 1.5) & (t <= end)
        if mask.sum() < 3:
            continue
        segment = f[mask]
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            means, stds = np.nanmean(segment, axis=0), np.nanstd(segment, axis=0)
            lo, hi = np.nanmin(segment, axis=0), np.nanmax(segment, axis=0)
        good = np.flatnonzero(np.isfinite(segment).all(axis=1))
        delta = segment[good[-1]] - segment[good[0]] if len(good) > 1 else np.full(10, np.nan)
        x = np.concatenate([means, stds, hi - lo, delta])
        quality = float(np.mean(q[mask] >= .5))
        current = np.flatnonzero(t <= end)[-1]
        rows.append({'record': record, 'condition': condition, 'time_s': float(end),
                     'label': int(y[current]), 'quality': quality, 'x': x,
                     'is_fall_record': record.startswith('fall'), 'onset_s': onset})
    return rows


def summarize(rows):
    y = np.array([r['label'] for r in rows]); p = np.array([r['prediction'] for r in rows])
    valid = np.array([r['accepted'] for r in rows], bool)
    predicted = (p >= .5) & valid
    precision, recall, f1, _ = precision_recall_fscore_support(y, predicted, average='binary', zero_division=0)
    events, hits, false_prompts, hours = 0, 0, 0, 0.
    delays = []
    for record in sorted({r['record'] for r in rows}):
        seq = sorted([r for r in rows if r['record'] == record], key=lambda r:r['time_s'])
        if seq[0]['is_fall_record']:
            events += 1
            onset = seq[0]['onset_s']
            matched = [r['time_s'] - onset for r in seq
                       if r['accepted'] and r['prediction'] >= .5 and onset is not None
                       and 0 <= r['time_s'] - onset <= 10]
            if matched:
                hits += 1; delays.append(min(matched))
        # Nonfall windows, including the beginning of fall recordings.
        # Refractory period merges successive flags into one false prompt.
        last_false = -np.inf
        for r in seq:
            if not r['label']:
                hours += .5 / 3600
                if r['accepted'] and r['prediction'] >= .5 and r['time_s'] - last_false >= 5:
                    false_prompts += 1; last_false = r['time_s']
    return {'windows': len(rows), 'coverage': float(valid.mean()),
            'window_precision': float(precision), 'window_recall': float(recall), 'window_f1': float(f1),
            'window_auprc_unconditional': float(average_precision_score(y, p)),
            'fall_events': events, 'events_detected_within_10s': hits,
            'event_recall': hits / events if events else None,
            'median_delay_s': float(np.median(delays)) if delays else None,
            'false_prompts': false_prompts, 'nonfall_window_hours': hours,
            'false_prompts_per_nonfall_window_hour': false_prompts / hours if hours else None}


def evaluate(records):
    by_condition = {c: sum([aggregate(r, c) for r in records], []) for c in CONDITIONS}
    labels = np.array([r.startswith('fall') for r in records], int)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(records, labels))
    models = {
        'logistic': lambda: make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(),
                                          LogisticRegression(C=1, class_weight='balanced', max_iter=1000, random_state=42)),
        'random_forest': lambda: make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                                               RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=3,
                                                                      class_weight='balanced', random_state=42, n_jobs=2)),
        'mlp': lambda: make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), StandardScaler(),
                                     MLPClassifier(hidden_layer_sizes=(32,16), alpha=.1, max_iter=800, random_state=42))}
    predictions, split_manifest, summary = [], [], []
    for fold, (train_indices, test_indices) in enumerate(folds):
        train_ids = {records[i] for i in train_indices}; test_ids = {records[i] for i in test_indices}
        split_manifest.append({'fold': fold, 'train': sorted(train_ids), 'test': sorted(test_ids)})
        training = [r for r in by_condition['clean'] if r['record'] in train_ids]
        x = np.array([r['x'] for r in training]); y = np.array([r['label'] for r in training])
        assert train_ids.isdisjoint(test_ids)
        for model_name, make in models.items():
            model = make(); model.fit(x, y)
            for condition in CONDITIONS:
                testing = [r for r in by_condition[condition] if r['record'] in test_ids]
                probs = model.predict_proba(np.array([r['x'] for r in testing]))[:,1]
                for r, prob in zip(testing, probs):
                    item = {k:v for k,v in r.items() if k != 'x'}
                    item.update(fold=fold, model=model_name, prediction=float(prob))
                    predictions.append(item)
    for name in models:
        for condition in CONDITIONS:
            subset = [r for r in predictions if r['model'] == name and r['condition'] == condition]
            for policy in ['unconditional', 'pose_quality_0.5']:
                use = [dict(r, accepted=policy == 'unconditional' or r['quality'] >= .5) for r in subset]
                summary.append(dict(model=name, condition=condition, policy=policy, **summarize(use)))
    OUT.mkdir(parents=True, exist_ok=True)
    for filename, rows in [('ur_predictions.csv', predictions), ('ur_summary.csv', summary)]:
        with (OUT / filename).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    report = {'dataset': f'Official UR RGB camera 0: {sum(r.startswith("fall") for r in records)} falls + {sum(r.startswith("adl") for r in records)} ADLs',
              'recording_count': len(records), 'split': '5-fold recording-stratified OOF, random_state=42',
              'subject_independent': False, 'trained_on': 'clean RGB-derived pose windows only',
              'test_conditions': CONDITIONS, 'thresholds': 'Prediction=.5; fixed pose eligibility=.5; not optimized on outcomes',
              'limitations': ['Small convenience subset', 'Same identities may occur across recording folds',
                             'Transition/posture labels transferred by camera-0 frame index',
                             'Sparse labels reduce assessed coverage', 'No physiological labels or clinical validation',
                             'False prompts/hour on short clips is unstable and not a home deployment estimate'],
              'folds': split_manifest, 'metrics': summary}
    (OUT / 'ur_results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


def main():
    global OUT
    parser = argparse.ArgumentParser(); parser.add_argument('--extract-only', action='store_true')
    parser.add_argument('--full',action='store_true',help='Evaluate all 30 falls + 40 ADLs into results/expanded')
    parser.add_argument('--available',action='store_true',help='Evaluate all fully acquired RGB/timestamp pairs into results/expanded')
    parser.add_argument('--published-cohort',action='store_true',help='Reproduce exactly the 57 recording IDs in the saved expanded fold manifest')
    args = parser.parse_args()
    if sum((args.full,args.available,args.published_cohort))>1:
        parser.error('Choose only one of --full, --available, or --published-cohort')
    labels = get_labels()
    records = [f'{kind}-{i:02d}' for kind,count in ([('fall',30),('adl',40)] if args.full else [('fall',10),('adl',10)]) for i in range(1,count+1)]
    if args.available:
        records=sorted(p.name.replace('-cam0-rgb.zip','') for p in (DATA/'ur').glob('*-cam0-rgb.zip') if p.with_name(p.name.replace('-cam0-rgb.zip','-data.csv')).exists())
    if args.published_cohort:
        manifest=json.loads((OUT/'expanded/ur_results.json').read_text(encoding='utf-8'))
        records=sorted(set(manifest['folds'][0]['train']+manifest['folds'][0]['test']))
        if len(records)!=57:raise ValueError('Expected the published 57-recording manifest')
    if args.full or args.available or args.published_cohort:OUT=OUT/'expanded'
    for record in records:
        file = DATA / 'ur' / f'{record}-cam0-rgb.zip'
        if not file.exists():
            raise FileNotFoundError(file)
        for condition in CONDITIONS:
            extract_record(file, condition, labels)
    if not args.extract_only:
        evaluate(records)


if __name__ == '__main__':
    main()
