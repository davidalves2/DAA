"""Final blend under the relaxed adoption rule.

New rule (recorded in docs/plano_melhorias.md §15, at the user's request):
a candidate is adopted if it wins >= 4/5 folds with mean delta >= +0.002, or
>= 3/5 folds with mean delta >= +0.005. Weights are fixed a priori (equal or
0.5/0.25/0.25), never tuned on the OOF.

Components (all 5-fold OOF on the 339 base):
  ordinal   3-family blend, NB03 reproduction (148/3655 rows differ from the
            delivered sub07 CSV)              data/sub07_oof.npz
  tabpfn    M1b screen, +0.0056, 5/5      data/exp_m1b_tabpfn_proba.npz
  moe       MOE-B, +0.0036, 4/5           data/exp_moe_oof.npz

Run: conda run -n daa python notebooks/exp/final_blend_relaxed.py
"""
import json
import os

from sklearn.metrics import f1_score

from delivery import (DATA_DIR, blend, decide, folds, load_base, load_proba, target,
                      write_result)

OUT = f'{DATA_DIR}/exp_final_blend.json'

tr, _ = load_base('339')
y, fmin = target(tr)
pid = tr['PID'].to_numpy()
P = {'ordinal': load_proba(f'{DATA_DIR}/sub07_oof.npz', pid, key='oof_proba'),
     'tabpfn': load_proba(f'{DATA_DIR}/exp_m1b_tabpfn_proba.npz', y=y)}
if os.path.exists(f'{DATA_DIR}/exp_moe_oof.npz'):
    P['moe'] = load_proba(f'{DATA_DIR}/exp_moe_oof.npz', pid)
else:
    print('SEM exp_moe_oof.npz — so a mistura ordinal+tabpfn', flush=True)

folds = folds(y)

ref = decide(P['ordinal'], fmin)
f_ref = float(f1_score(y, ref, average='macro'))


def avaliar(nome, pesos):
    pred = decide(blend(P, pesos), fmin)
    f = float(f1_score(y, pred, average='macro'))
    venceu = sum(f1_score(y[b], pred[b], average='macro') >
                f1_score(y[b], ref[b], average='macro') for _, b in folds)
    print(f'{nome:28s} {f:.4f}  delta {f - f_ref:+.4f}  folds {venceu}/5', flush=True)
    return {'variante': nome, 'f1': round(f, 4), 'delta': round(f - f_ref, 4),
            'folds_ganhos': int(venceu)}


res = {'referencia_ordinal': round(f_ref, 4), 'variantes': []}
for nome, pesos in [('ordinal + tabpfn 0.5', {'ordinal': 0.5, 'tabpfn': 0.5})]:
    res['variantes'].append(avaliar(nome, pesos))
if 'moe' in P:
    for nome, pesos in [
        ('ordinal + moe 0.5', {'ordinal': 0.5, 'moe': 0.5}),
        ('ordinal + tab + moe 1/3', {'ordinal': 1 / 3, 'tabpfn': 1 / 3, 'moe': 1 / 3}),
        ('ord 0.5 tab 0.25 moe 0.25', {'ordinal': 0.5, 'tabpfn': 0.25, 'moe': 0.25}),
    ]:
        res['variantes'].append(avaliar(nome, pesos))

write_result(OUT, res)
print(json.dumps(res, indent=2))
