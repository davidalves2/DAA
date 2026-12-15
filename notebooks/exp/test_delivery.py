"""Self-checks for the shared delivery module (notebooks/exp/delivery.py).

Run from the repo root: conda run -n daa python notebooks/exp/test_delivery.py
No pytest: plain asserts, exits non-zero on the first failure.
"""
import csv
import glob
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import delivery

EXP = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(EXP))


def raises(fn):
    try:
        fn()
    except AssertionError:
        return
    raise AssertionError('did not raise AssertionError')


def ref_decide(p, fmin, thr=0.40):
    """Loop version of decide: argmax at/above thr, else count of cumsum < 0.5."""
    out = []
    for row, f in zip(p, fmin):
        k = int(row.argmax()) if row.max() >= thr else int((np.cumsum(row) < 0.5).sum())
        out.append(max(k, int(f)))
    return np.array(out, dtype=int)


def ref_ordinal(make_model, Xa, ya, Xb):
    """Loop version of ordinal_proba, independent of delivery.py."""
    from sklearn.utils.class_weight import compute_sample_weight
    w = compute_sample_weight('balanced', ya)
    acima = np.zeros((len(Xb), 15))
    for k in range(15):
        m = make_model()
        m.fit(Xa, (ya > k).astype(int), sample_weight=w)
        acima[:, k] = m.predict_proba(Xb)[:, 1]
    acima = np.minimum.accumulate(acima, axis=1)
    p = np.column_stack([1 - acima[:, 0], acima[:, :-1] - acima[:, 1:], acima[:, -1]])
    p = np.clip(p, 1e-6, None)
    return p / p.sum(1, keepdims=True)


rng = np.random.default_rng(0)

# 1. decide vs reference
peak = lambda n: rng.dirichlet(np.full(16, 0.2), n)
cases = [
    ('normalized', peak(40), None),
    ('unnormalized', peak(40) * rng.uniform(0.1, 5, (40, 1)), None),
    ('max exactly 0.40', np.array([[0.40, 0.35, 0.25] + [0.0] * 13]), np.array([0])),
    ('max just below 0.40', np.array([[0.3999, 0.35, 0.2501] + [0.0] * 13]), np.array([0])),
    ('flat row', np.full((1, 16), 1 / 16), np.array([9])),
    ('cumsum hits 0.5', np.array([0.3, 0.2] + [0.5 / 14] * 14)[None], np.array([0])),
]
argmax_rows = med_rows = med_floor = 0
for name, p, fmin in cases:
    if fmin is None:
        fmin = rng.integers(0, 16, len(p))
    got, want = delivery.decide(p, fmin), ref_decide(p, fmin)
    assert np.array_equal(got, want), f'decide {name}: {got} != {want}'
    assert np.array_equal(delivery.median_band(p), (np.cumsum(p, 1) < 0.5).sum(1))
    med = p.max(1) < 0.40
    band = np.where(med, (np.cumsum(p, 1) < 0.5).sum(1), p.argmax(1))
    argmax_rows += int((~med).sum())
    med_rows += int(med.sum())
    med_floor += int((med & (fmin > band)).sum())
assert (delivery.decide(cases[2][1], np.array([0]))[0] == 0)  # 0.40 uses argmax
assert (delivery.decide(cases[3][1], np.array([0]))[0] == 1)  # below 0.40 uses median
assert (delivery.decide(cases[4][1], np.array([0]))[0] == 7)  # flat: 7 cumsums < 0.5
assert (delivery.decide(cases[4][1], np.array([9]))[0] == 9)  # floor wins
assert (delivery.decide(cases[5][1], np.array([0]))[0] == 1)  # 0.5 is not < 0.5
assert argmax_rows and med_rows and med_floor, (argmax_rows, med_rows, med_floor)
print(f'decide: {sum(len(p) for _, p, _ in cases)} rows OK '
      f'(argmax {argmax_rows}, median {med_rows}, median+floor {med_floor})')

# 2. blend
P = peak(20)
assert np.allclose(delivery.blend({'a': P, 'b': P}, {'a': 0.5, 'b': 0.5}), P)
raises(lambda: delivery.blend({'a': P, 'b': P}, {'a': 0.5, 'b': 0.6}))
assert np.allclose(delivery.blend({'a': 3 * P, 'b': P}, {'a': 0.5, 'b': 0.5}), P)
print('blend: OK')

# 3. load_proba / save_proba
P5, pid, y5 = rng.dirichlet(np.ones(16), 5), np.arange(100, 105), np.arange(5)
with tempfile.TemporaryDirectory() as d:
    f1, f2, f3 = (os.path.join(d, n) for n in ('tiny.npz', 'tiny_oof.npz', 'tiny_bare.npz'))
    np.savez(f1, proba=P5, pid=pid, y=y5)
    np.savez(f2, oof_proba=P5, pid=pid, y=y5)
    np.savez(f3, proba=P5)  # no alignment key
    assert np.allclose(delivery.load_proba(f1, pid=pid, y=y5), P5)
    raises(lambda: delivery.load_proba(f1, pid=pid + 1))
    raises(lambda: delivery.load_proba(f1, y=y5 + 1))
    raises(lambda: delivery.load_proba(f3))  # refuses an unverifiable file
    assert np.allclose(delivery.load_proba(f2, pid=pid, y=y5, key='oof_proba'), P5)
    delivery.save_proba(f3, P5, pid=pid)
    assert np.allclose(delivery.load_proba(f3, pid=pid), P5)
    raises(lambda: delivery.save_proba(f3, P5))  # must keep an alignment key
print('load_proba/save_proba: OK')

# 4. decide lives only in the shared module; scan scripts AND notebooks
needle = 'def ' + 'decide('  # split so this scan does not match its own source
hits = []
for f in sorted(glob.glob(os.path.join(EXP, '*.py'))):
    with open(f) as fh:
        if needle in fh.read():
            hits.append(os.path.basename(f))
assert hits == ['delivery.py'], hits
nb_hits = []
for f in sorted(glob.glob(os.path.join(ROOT, 'notebooks', '*.ipynb'))):
    with open(f) as fh:
        nb = json.load(fh)
    src = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
    if needle in src:
        nb_hits.append(os.path.basename(f))
assert nb_hits == [], nb_hits
print(f'rule uniqueness: {hits} in exp/, none in notebooks/ OK')

# 5. protocol: folds / holdout / load_base
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

yy = np.tile(np.arange(16), 8)
old = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(yy)), yy))
for (a, b), (c, e) in zip(delivery.folds(yy), old):
    assert np.array_equal(a, c) and np.array_equal(b, e)
if (delivery.DATA_DIR / 'train_nb02.csv').exists():
    tr311, te311 = delivery.load_base('311')
    y311, fmin311 = delivery.target(tr311)
    assert len(y311) == delivery.N_TRAIN and len(fmin311) == len(y311)
    assert list(tr311.columns.drop(delivery.TARGET)) == list(te311.columns)
    assert delivery.feature_cols(tr311) == [c for c in tr311.columns if c not in ('PID', delivery.TARGET)]
    sp = delivery.DATA_DIR / 'nb18_split.npz'
    if sp.exists():
        z = np.load(sp)
        itr, ite = delivery.holdout(y311)
        assert np.array_equal(itr, z['itr']) and np.array_equal(ite, z['ite']), 'holdout mudou'
    assert np.array_equal(delivery.balanced_weights(yy), compute_sample_weight('balanced', yy))
else:
    print('load_base: skipped (no data/train_nb02.csv)')
print('protocol: folds/holdout/load_base OK')

# 6. record: adopt / write_result / read_result / variant
assert delivery.adopt(0.002, 4) and delivery.adopt(0.005, 3)
assert not delivery.adopt(0.0019, 5) and not delivery.adopt(0.0049, 3) and not delivery.adopt(0.002, 3)
assert delivery.adopt(0.010, 5, relaxed=False) and not delivery.adopt(0.0099, 5, relaxed=False)
assert not delivery.adopt(0.020, 4, relaxed=False)
payload = {'referencia': 0.5, 'variantes': [{'variante': 'a', 'f1': 0.51, 'delta': 0.01, 'folds_ganhos': 5}]}
with tempfile.TemporaryDirectory() as d:
    rp = os.path.join(d, 'r.json')
    delivery.write_result(rp, payload)
    assert delivery.read_result(rp) == payload
    assert delivery.variant(payload, 'a')['f1'] == 0.51
    raises(lambda: delivery.variant(payload, 'b'))
    raises(lambda: delivery.write_result(os.path.join(d, 'bad.json'), {'variantes': [{'variante': 'a'}]}))
print('record: adopt/write/read/variant OK')

# 7. ordinal_proba vs an independent loop
from sklearn.linear_model import LogisticRegression

Xo = rng.normal(size=(48, 6))
yo = np.tile(np.arange(16), 3)[rng.permutation(48)]
mk = lambda: LogisticRegression(max_iter=500)
assert np.allclose(delivery.ordinal_proba(mk, Xo, yo, Xo[:20]), ref_ordinal(mk, Xo, yo, Xo[:20]),
                   atol=1e-12)
print('ordinal_proba: OK')

# 8. submission writer
EXAMPLE = delivery.DATA_DIR / 'example_submission_10.csv'
if EXAMPLE.exists():
    ex = pd.read_csv(EXAMPLE)
    pred = np.zeros(len(ex), dtype=int)
    with tempfile.TemporaryDirectory() as d:
        old_dir = delivery.SUB_DIR
        delivery.SUB_DIR = Path(d)
        try:
            assert delivery.submission_name('sub_teste.csv', pred) == 'sub_teste.csv'
            pd.DataFrame({'RowId': ex.RowId, 'AGE_RANGE': (pred + 1) % 16}).to_csv(
                Path(d) / 'sub_teste.csv', index=False)
            assert delivery.submission_name('sub_teste.csv', pred) == 'sub_teste_reproduzido.csv'
            os.environ['NB03_OVERWRITE'] = '1'
            assert delivery.submission_name('sub_teste.csv', pred) == 'sub_teste.csv'
            del os.environ['NB03_OVERWRITE']
            out = pd.read_csv(delivery.write_submission(pred, 'sub_out.csv'))
            assert list(out.columns) == list(ex.columns) and list(out.RowId) == list(ex.RowId)
            raises(lambda: delivery.write_submission(pred[:-1], 'sub_bad.csv'))
        finally:
            delivery.SUB_DIR = old_dir
    print('submission writer: OK')
else:
    print('submission writer: skipped (no example file)')

# 9. submission format on disk
SUBS = delivery.SUB_DIR
if not (EXAMPLE.exists() and os.path.isdir(SUBS)):
    print('submissions: skipped (no submissions/ or example file)')
else:
    with open(EXAMPLE, newline='') as fh:
        ex_rows = list(csv.reader(fh))
    header, rowid = ex_rows[0], [r[0] for r in ex_rows[1:]]
    files = sorted(glob.glob(os.path.join(SUBS, 'sub*.csv')))
    for f in files:
        with open(f, newline='') as fh:
            rows = list(csv.reader(fh))
        assert rows[0] == header, f'{f}: header {rows[0]}'
        assert len(rows) - 1 == 3655, f'{f}: {len(rows) - 1} rows'
        assert [r[0] for r in rows[1:]] == rowid, f'{f}: RowId'
        for r in rows[1:]:
            assert len(r) == 2 and r[1].isdigit() and 0 <= int(r[1]) <= 15, f'{f}: {r}'
    print(f'submissions: {len(files)} files OK')

print('OK')
