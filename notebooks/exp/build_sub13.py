"""Build sub13 from the adopted 1/3 blend (ordinal + TabPFN + ordinal top-12).

OOF: 0.5171 vs sub12 0.5143 (+0.0028, 4/5) -> relaxed rule §15.
Guards: OOF variant passes; header/rows/RowId match the official example; every
test view is aligned with the test PID order.

Run: conda run -n daa python notebooks/exp/build_sub13.py
"""
import numpy as np
import pandas as pd

from delivery import (DATA_DIR, N_CLASSES, N_TEST, N_TRAIN, SUB_DIR, TARGET, adopt, blend, decide,
                      load_base, load_proba, read_result, submission_name, target, variant,
                      write_submission)

FICHEIRO = 'sub13_ordinal_tabpfn_top12.csv'

res = read_result(DATA_DIR / 'exp_final_blend_v5.json')
v = variant(res, 'ord tab t12 1/3')
assert adopt(v['delta'], v['folds_ganhos']), v

tr, te = load_base('339')
y, _ = target(tr)
fmin = te['FAIXA_MINIMA'].to_numpy().astype(int)
pid_te = te['PID'].to_numpy()
P = {
    'ordinal': load_proba(DATA_DIR / 'sub07_test_proba.npz', pid=pid_te),
    'tabpfn': load_proba(DATA_DIR / 'exp_tabpfn_test_proba.npz', pid=pid_te),
    'top12': load_proba(DATA_DIR / 'exp_ordinal_top12_test_proba.npz', pid=pid_te),
}
assert all(p.shape == (N_TEST, N_CLASSES) for p in P.values())

# A vista ordinal e a reproducao do NB03, nao o CSV entregue: dizer quanto diferem.
sub07 = pd.read_csv(SUB_DIR / 'sub07_ordinal_3modelos_mediana.csv')[TARGET].to_numpy()
repro = np.load(DATA_DIR / 'sub07_test_proba.npz')['previsoes']
print(f'vista ordinal = reproducao do NB03; difere da sub07 entregue em '
      f'{(repro != sub07).sum()} de {len(sub07)} linhas')
pred = decide(blend(P, {k: 1 / 3 for k in P}), fmin)
assert pred.min() >= 0 and pred.max() < N_CLASSES

nome = submission_name(FICHEIRO, pred)
write_submission(pred, nome)
print(f'escrito submissions/{nome}: {len(pred)} linhas')
print('OOF do blend:', {k: v[k] for k in ('f1', 'delta', 'folds_ganhos')})
dist = pd.DataFrame({'treino %': np.bincount(y, minlength=N_CLASSES) / N_TRAIN * 100,
                     'teste previsto %': np.bincount(pred, minlength=N_CLASSES) / N_TEST * 100}).round(1)
print(dist.T.to_string())
