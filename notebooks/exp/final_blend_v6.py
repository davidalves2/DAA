"""Does the neural network add to the delivered blend? (relaxed rule §15)

Reference: sub13 = 1/3 ordinal + 1/3 TabPFN + 1/3 ordinal-top12 (OOF 0.5171).
NN views: nn351 (0.4290) and nn_arquivo (0.4269); the one-hot and stronger nets
are worse, so only the best two are tried.

Run: conda run -n daa python notebooks/exp/final_blend_v6.py
"""
from sklearn.metrics import f1_score

from delivery import (DATA_DIR, adopt, blend, decide, folds, load_base, load_proba,
                      target, write_result)

OUT = f'{DATA_DIR}/exp_final_blend_v6.json'

tr, _ = load_base('339')
y, fmin = target(tr)
pid = tr['PID'].to_numpy()
P = {
    'ordinal': load_proba(f'{DATA_DIR}/sub07_oof.npz', pid, key='oof_proba'),
    'tabpfn': load_proba(f'{DATA_DIR}/exp_m1b_tabpfn_proba.npz', y=y),
    'top12': load_proba(f'{DATA_DIR}/exp_ordinal_top12_oof.npz', y=y),
    'nn': load_proba(f'{DATA_DIR}/exp_nn351_oof.npz', pid),
    'nn_arq': load_proba(f'{DATA_DIR}/exp_nn_arquivo_oof.npz', y=y),
}
folds = folds(y)

sub13 = blend(P, {'ordinal': 1 / 3, 'tabpfn': 1 / 3, 'top12': 1 / 3})
ref = decide(sub13, fmin)
f_ref = float(f1_score(y, ref, average='macro'))
print(f'sub13 reference: {f_ref:.4f}', flush=True)
res = {'referencia_sub13': round(f_ref, 4), 'variantes': []}
for nome, p in [
    ('sub13', sub13),
    ('0,8 sub13 + 0,2 nn351', blend({'sub13': sub13, 'nn': P['nn']}, {'sub13': 0.8, 'nn': 0.2})),
    ('0,7 sub13 + 0,3 nn351', blend({'sub13': sub13, 'nn': P['nn']}, {'sub13': 0.7, 'nn': 0.3})),
    ('0,8 sub13 + 0,2 nn_arquivo',
     blend({'sub13': sub13, 'nn_arq': P['nn_arq']}, {'sub13': 0.8, 'nn_arq': 0.2})),
    ('4 vistas 1/4 (com nn)',
     blend(P, {'ordinal': 0.25, 'tabpfn': 0.25, 'top12': 0.25, 'nn': 0.25})),
]:
    pred = decide(p, fmin)
    f = float(f1_score(y, pred, average='macro'))
    v = sum(f1_score(y[b], pred[b], average='macro') >
            f1_score(y[b], ref[b], average='macro') for _, b in folds)
    r = {'variante': nome, 'f1': round(f, 4), 'delta': round(f - f_ref, 4),
         'folds_ganhos': int(v), 'adotar': adopt(f - f_ref, v)}
    res['variantes'].append(r)
    print(f"{nome:32s} {f:.4f}  d={f - f_ref:+.4f}  folds={v}/5  adotar={r['adotar']}",
          flush=True)
write_result(OUT, res)
