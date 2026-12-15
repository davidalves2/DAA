"""Blend with the ordinal top-12 view (relaxed rule §15).

Reference: sub12 (0.5 ordinal + 0.5 TabPFN), OOF 0.5143. Weights fixed a priori.

Run: conda run -n daa python notebooks/exp/final_blend_v5.py
"""
from sklearn.metrics import f1_score

from delivery import (DATA_DIR, adopt, blend, decide, folds, load_base, load_proba,
                      target, write_result)

OUT = f'{DATA_DIR}/exp_final_blend_v5.json'

tr, _ = load_base('339')
y, fmin = target(tr)
pid = tr['PID'].to_numpy()
P = {
    'ordinal': load_proba(f'{DATA_DIR}/sub07_oof.npz', pid, key='oof_proba'),
    'tabpfn': load_proba(f'{DATA_DIR}/exp_m1b_tabpfn_proba.npz', y=y),
    'top12': load_proba(f'{DATA_DIR}/exp_ordinal_top12_oof.npz', y=y),
}
folds = folds(y)

ref = decide(blend(P, {'ordinal': 0.5, 'tabpfn': 0.5}), fmin)
f_ref = float(f1_score(y, ref, average='macro'))
print(f'sub12 reference: {f_ref:.4f}; top12 view alone: '
      f"{f1_score(y, decide(P['top12'], fmin), average='macro'):.4f}", flush=True)
res = {'referencia_sub12': round(f_ref, 4), 'variantes': []}
for nome, pesos in [
    ('sub12', {'ordinal': 0.5, 'tabpfn': 0.5}),
    ('ord 0.4 tab 0.4 t12 0.2', {'ordinal': 0.4, 'tabpfn': 0.4, 'top12': 0.2}),
    ('ord 0.5 tab 0.25 t12 0.25', {'ordinal': 0.5, 'tabpfn': 0.25, 'top12': 0.25}),
    ('ord tab t12 1/3', {'ordinal': 1 / 3, 'tabpfn': 1 / 3, 'top12': 1 / 3}),
]:
    pred = decide(blend(P, pesos), fmin)
    f = float(f1_score(y, pred, average='macro'))
    v = sum(f1_score(y[b], pred[b], average='macro') >
            f1_score(y[b], ref[b], average='macro') for _, b in folds)
    r = {'variante': nome, 'f1': round(f, 4), 'delta': round(f - f_ref, 4),
         'folds_ganhos': int(v), 'adotar': adopt(f - f_ref, v)}
    res['variantes'].append(r)
    print(f"{nome:30s} {f:.4f}  d={f - f_ref:+.4f}  folds={v}/5  adotar={r['adotar']}",
          flush=True)
write_result(OUT, res)
