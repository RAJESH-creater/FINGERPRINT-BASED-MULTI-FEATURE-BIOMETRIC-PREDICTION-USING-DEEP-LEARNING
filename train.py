"""
train.py  –  Fingerprint Multi-Task Biometric Classifier Training
=================================================================
Usage:
    python train.py --data /path/to/dataset --model fingerprint_model.pkl

Filename convention required:
    {SubjectID}__{M/F}_{Left/Right}_{index/little/middle/ring/thumb}_finger.BMP

Example:
    10__M_Left_index_finger.BMP
    25__F_Right_thumb_finger.BMP
"""
import os, re, sys, argparse, pickle, warnings
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from fp_features import featurize

warnings.filterwarnings('ignore')

GENDER_MAP = {'M': 0, 'F': 1}
HAND_MAP   = {'Left': 0, 'Right': 1}
FINGER_MAP = {'index': 0, 'little': 1, 'middle': 2, 'ring': 3, 'thumb': 4}
INV_GENDER = {0: 'Male',   1: 'Female'}
INV_HAND   = {0: 'Left',   1: 'Right'}
INV_FINGER = {0: 'Index',  1: 'Little', 2: 'Middle', 3: 'Ring', 4: 'Thumb'}

FNAME_RE = re.compile(
    r'(\d+)__([MF])_(Left|Right)_(index|little|middle|ring|thumb)_finger\.(BMP|bmp|PNG|png|JPG|jpg|TIFF|tiff)',
    re.IGNORECASE
)

def parse_filename(fname):
    m = FNAME_RE.match(os.path.basename(fname))
    if not m:
        return None
    sid, gender, hand, finger, _ = m.groups()
    return {
        'subject_id': int(sid),
        'gender': GENDER_MAP[gender.upper()],
        'hand':   HAND_MAP[hand],
        'finger': FINGER_MAP[finger.lower()],
    }


def load_dataset(data_dir):
    exts = {'.bmp', '.png', '.jpg', '.jpeg', '.tiff', '.tif'}
    files = sorted([f for f in os.listdir(data_dir)
                    if os.path.splitext(f)[1].lower() in exts])
    X, yg, yh, yf, sids = [], [], [], [], []
    skipped = 0
    print(f"\n[Dataset] Found {len(files)} image files in: {data_dir}")
    for i, fname in enumerate(files):
        p = parse_filename(fname)
        if p is None:
            skipped += 1
            continue
        path = os.path.join(data_dir, fname)
        feat = featurize(path)
        X.append(feat)
        yg.append(p['gender'])
        yh.append(p['hand'])
        yf.append(p['finger'])
        sids.append(p['subject_id'])
        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(files)} ...")

    print(f"[Dataset] Loaded {len(X)} samples  |  Skipped {skipped} (bad filename)")
    print(f"[Dataset] Feature dim = {len(X[0])}")
    print(f"[Dataset] Subjects: {len(np.unique(sids))}  |  "
          f"Male: {sum(yg)==0} / Female: {sum(yg)}")
    return (np.array(X, dtype=np.float32),
            np.array(yg), np.array(yh), np.array(yf), np.array(sids))


def train(data_dir, model_path):
    X, yg, yh, yf, sids = load_dataset(data_dir)

    # Subject-wise split (no data leakage between subjects)
    unique_subj = np.unique(sids)
    gender_per_subj = np.array([yg[sids == s][0] for s in unique_subj])
    try:
        train_subj, val_subj = train_test_split(
            unique_subj, test_size=0.20, random_state=42,
            stratify=gender_per_subj)
    except ValueError:
        train_subj, val_subj = train_test_split(
            unique_subj, test_size=0.20, random_state=42)

    tr = np.isin(sids, train_subj)
    va = np.isin(sids, val_subj)
    print(f"\n[Split]  Train samples: {tr.sum()}  |  Val samples: {va.sum()}")

    saved_models, saved_scalers = {}, {}

    task_configs = [
        ('gender', yg,
         SVC(kernel='rbf', C=50, gamma='scale', probability=True,
             class_weight='balanced', random_state=42)),
        ('hand',   yh,
         RandomForestClassifier(n_estimators=300, class_weight='balanced',
                                random_state=42, n_jobs=-1)),
        ('finger', yf,
         RandomForestClassifier(n_estimators=300, class_weight='balanced',
                                random_state=42, n_jobs=-1)),
    ]

    for task, y, clf in task_configs:
        print(f"\n{'='*50}")
        print(f" Training: {task.upper()}")
        print(f"{'='*50}")

        sc = StandardScaler()
        X_tr = sc.fit_transform(X[tr])
        X_va = sc.transform(X[va])
        y_tr, y_va = y[tr], y[va]

        clf.fit(X_tr, y_tr)

        tr_acc = accuracy_score(y_tr, clf.predict(X_tr))
        va_acc = accuracy_score(y_va, clf.predict(X_va))
        print(f"  Train Accuracy : {tr_acc:.4f} ({tr_acc*100:.1f}%)")
        print(f"  Val   Accuracy : {va_acc:.4f} ({va_acc*100:.1f}%)")
        print(f"\n  Validation Report:")
        print(classification_report(y_va, clf.predict(X_va), zero_division=0))

        saved_models[task]  = clf
        saved_scalers[task] = sc

    meta = {
        'models':     saved_models,
        'scalers':    saved_scalers,
        'inv_gender': INV_GENDER,
        'inv_hand':   INV_HAND,
        'inv_finger': INV_FINGER,
    }
    with open(model_path, 'wb') as f:
        pickle.dump(meta, f)
    print(f"\n[Done] Models saved → {model_path}\n")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Train fingerprint biometric classifier')
    ap.add_argument('--data',  default='img1',                    help='Dataset folder')
    ap.add_argument('--model', default='fingerprint_model.pkl',   help='Output model file')
    args = ap.parse_args()
    train(args.data, args.model)
