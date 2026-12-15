"""Delivery rule, data interface and experiment record - one copy for the live code.

Paths:      ROOT / DATA_DIR / SUB_DIR resolve once from this file, whatever the cwd.
Protocol:   folds / load_base / target / feature_cols / balanced_weights / xgb_recipe.
Delivery:   decide / blend / load_proba / save_proba / submission_name / write_submission.
Record:     adopt / variant / read_result / write_result.
Ordinal:    ordinal_proba, the 15-binary Frank & Hall recipe.

Run from the repo root (`python notebooks/exp/<script>.py`); in a notebook,
`sys.path.insert(0, 'exp')` first (or 'notebooks/exp' from the repo root).
Historical scripts in exp/ may predate this module; new or changed scripts must import it.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data'
SUB_DIR = ROOT / 'submissions'
TARGET = 'AGE_RANGE'
N_TRAIN, N_TEST, N_CLASSES = 10962, 3655, 16

# Conventions as named values: one home, overridable per call, never a second file.
THRESHOLD = 0.40                    # decide: argmax at/above, median band below
N_SPLITS, SEED = 5, 42              # the fixed CV split
HOLDOUT_SIZE = 0.2                  # the screening holdout
ADOPT_RELAXED = ((0.002, 4), (0.005, 3))   # (delta, folds won), docs/plano_melhorias.md §15
ADOPT_STRICT = ((0.010, 5),)


# ---------------------------------------------------------------- protocol
def folds(y, n_splits=N_SPLITS, seed=SEED):
    """The fixed CV split: StratifiedKFold(n, shuffle, seed) on the target."""
    from sklearn.model_selection import StratifiedKFold
    y = np.asarray(y)
    return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed)
                .split(np.zeros(len(y)), y))


def holdout(y, test_size=HOLDOUT_SIZE, seed=SEED):
    """The 80/20 holdout used by the screening bench (same as data/nb18_split.npz)."""
    from sklearn.model_selection import StratifiedShuffleSplit
    y = np.asarray(y)
    return next(StratifiedShuffleSplit(1, test_size=test_size, random_state=seed)
                .split(np.zeros(len(y)), y))


def load_base(name='339'):
    """Load a base by feature count: '339' (delivery) or '311' (experiments).

    PID stays a column. Asserts train/test column agreement and PID uniqueness.
    """
    assert name in ('311', '339'), name
    suffix = '' if name == '311' else '_339'
    tr = pd.read_csv(DATA_DIR / f'train_nb02{suffix}.csv')
    te = pd.read_csv(DATA_DIR / f'test_nb02{suffix}.csv')
    assert len(tr) == N_TRAIN and len(te) == N_TEST, (len(tr), len(te))
    assert tr['PID'].is_unique and te['PID'].is_unique, 'PID repetido'
    assert list(tr.columns.drop(TARGET)) == list(te.columns), 'colunas treino/teste diferentes'
    return tr, te


def target(tr):
    """(y, FAIXA_MINIMA) as int arrays, in the base's row order."""
    return tr[TARGET].to_numpy().astype(int), tr['FAIXA_MINIMA'].to_numpy().astype(int)


def feature_cols(tr):
    return [c for c in tr.columns if c not in ('PID', TARGET)]


def balanced_weights(y):
    from sklearn.utils.class_weight import compute_sample_weight
    return compute_sample_weight('balanced', y)


def xgb_recipe(seed=42, **overrides):
    """The flat screening XGB (Notebook_18 defaults); pass overrides for variants."""
    from xgboost import XGBClassifier
    params = dict(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, reg_lambda=1.0, tree_method='hist', n_jobs=-1,
                  eval_metric='mlogloss')
    params.update(overrides)
    return XGBClassifier(random_state=seed, **params)


# ---------------------------------------------------------------- delivery
def median_band(p):
    """Band where the cumulative probability passes 50%."""
    return (np.cumsum(p, axis=1) < 0.5).sum(1)


def decide(p, fmin, thr=THRESHOLD):
    """Argmax if max prob >= thr, else the median band; then the FAIXA_MINIMA floor."""
    pred = np.where(p.max(1) >= thr, p.argmax(1), median_band(p))
    return np.maximum(pred, fmin)


def blend(views, weights):
    """Weighted sum of row-normalised views (weights must sum to 1)."""
    assert abs(sum(weights.values()) - 1) < 1e-9, weights
    out = None
    for k, w in weights.items():
        q = np.clip(np.asarray(views[k], dtype=np.float64), 1e-12, None)
        q = w * q / q.sum(1, keepdims=True)
        out = q if out is None else out + q
    return out


def load_proba(path, pid=None, y=None, key='proba'):
    """Load a probability matrix and check its row alignment at the seam.

    The npz must carry `pid` or `y`; when the caller passes the matching array,
    it must be equal. Rows must be valid distributions.
    """
    z = np.load(path)
    assert key in z.files, f'{path}: falta {key}'
    p = np.asarray(z[key], dtype=np.float64)
    assert 'pid' in z.files or 'y' in z.files, f'{path}: sem pid nem y, alinhamento nao verificavel'
    if pid is not None:
        assert 'pid' in z.files and np.array_equal(z['pid'], np.asarray(pid)), f'{path}: pid desalinhado'
    if y is not None:
        assert 'y' in z.files and np.array_equal(z['y'], np.asarray(y)), f'{path}: y desalinhado'
    assert not np.isnan(p).any(), f'{path}: NaN nas probabilidades'
    assert np.allclose(p.sum(1), 1, atol=1e-6), f'{path}: linhas nao somam 1'
    return p


def save_proba(path, proba, pid=None, y=None, key='proba'):
    """Write a probability cache that keeps its row alignment with it."""
    assert pid is not None or y is not None, 'guarda pid ou y para o alinhamento'
    extra = {}
    if pid is not None:
        extra['pid'] = np.asarray(pid)
    if y is not None:
        extra['y'] = np.asarray(y)
    np.savez_compressed(path, **{key: np.asarray(proba)}, **extra)


def base_fingerprint(name='339'):
    """SHA-256 of the base file, so a cache cannot outlive the data it was built on."""
    import hashlib
    suffix = '' if name == '311' else '_339'
    return hashlib.sha256((DATA_DIR / f'train_nb02{suffix}.csv').read_bytes()).hexdigest()


def save_cache(path, proba, base='339', key='proba', y=None):
    """save_proba plus the base fingerprint, for expensive recomputable results."""
    extra = {'y': np.asarray(y)} if y is not None else {}
    np.savez_compressed(path, **{key: np.asarray(proba)},
                        base_sha=np.array(base_fingerprint(base)), **extra)


def load_cache(path, base='339', key='proba', y=None):
    """Load a cache only if it was built on the same base (and y, when given)."""
    z = np.load(path)
    assert 'base_sha' in z.files, f'{path}: cache sem fingerprint; apagar para recalcular'
    assert z['base_sha'].item() == base_fingerprint(base), f'{path}: cache de outra base'
    if y is not None:
        assert 'y' in z.files and np.array_equal(z['y'], np.asarray(y)), f'{path}: y desalinhado'
    return z[key]


def save_csv_cache(path, df, base='339'):
    df.to_csv(path)
    Path(f'{path}.sha').write_text(base_fingerprint(base))


def load_csv_cache(path, base='339', **kwargs):
    sha = Path(f'{path}.sha')
    assert sha.exists() and sha.read_text() == base_fingerprint(base), \
        f'{path}: cache de outra base; apagar {path} e {sha}'
    return pd.read_csv(path, **kwargs)


def submission_name(name, pred, guard=True, env='NB03_OVERWRITE'):
    """Final CSV name: keep `name` unless a delivered file with other predictions exists."""
    path = SUB_DIR / name
    if guard and path.exists() and Path(path).suffix == '.csv':
        prev = pd.read_csv(path)[TARGET].to_numpy()
        if not np.array_equal(prev, np.asarray(pred)) and os.environ.get(env) != '1':
            return f'{Path(name).stem}_reproduzido{Path(name).suffix}'
    return name


def write_submission(pred, name):
    """The only writer to submissions/: example adapter plus format checks."""
    raw = np.asarray(pred)
    assert np.array_equal(raw, raw.astype(int)), 'previsoes nao inteiras'
    pred = raw.astype(int)
    ex = pd.read_csv(DATA_DIR / 'example_submission_10.csv')
    assert len(pred) == len(ex) == N_TEST, (len(pred), len(ex))
    assert pred.min() >= 0 and pred.max() < N_CLASSES, (pred.min(), pred.max())
    sub = pd.DataFrame({'RowId': ex['RowId'], TARGET: pred})
    assert list(sub.columns) == list(ex.columns)
    assert list(sub['RowId']) == list(ex['RowId'])
    SUB_DIR.mkdir(exist_ok=True)
    path = SUB_DIR / name
    sub.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------- record
def adopt(delta, folds_won, relaxed=True):
    """The adoption rule (docs/plano_melhorias.md §15) in one place."""
    return any(delta >= d and folds_won >= f
               for d, f in (ADOPT_RELAXED if relaxed else ADOPT_STRICT))


RESULT_KEYS = ('variante', 'f1', 'delta', 'folds_ganhos')


def write_result(path, payload):
    for v in payload.get('variantes', []):
        assert all(k in v for k in RESULT_KEYS), (path, v.keys())
    with open(path, 'w') as fh:
        json.dump(payload, fh, indent=2)


def read_result(path):
    """Read an experiment record and validate each variant at the seam."""
    with open(path) as fh:
        payload = json.load(fh)
    for v in payload.get('variantes', []):
        assert all(k in v for k in RESULT_KEYS), (path, v.keys())
    return payload


def variant(payload, name):
    """Select exactly one variant by name; fail loudly instead of taking the first."""
    hits = [v for v in payload['variantes'] if v['variante'] == name]
    assert len(hits) == 1, (name, [v['variante'] for v in payload['variantes']])
    return hits[0]


# ---------------------------------------------------------------- ordinal
def ordinal_proba(make_model, Xa, ya, Xb):
    """Frank & Hall: 15 binary 'band > k' models -> 16-band probabilities."""
    Xa, Xb, ya = np.asarray(Xa), np.asarray(Xb), np.asarray(ya)
    w = balanced_weights(ya)
    acima = np.zeros((len(Xb), 15))
    for k in range(15):
        m = make_model()
        m.fit(Xa, (ya > k).astype(int), sample_weight=w)
        acima[:, k] = m.predict_proba(Xb)[:, 1]
    acima = np.minimum.accumulate(acima, axis=1)
    p = np.column_stack([1 - acima[:, 0], acima[:, :-1] - acima[:, 1:], acima[:, -1]])
    p = np.clip(p, 1e-6, None)
    return p / p.sum(1, keepdims=True)
