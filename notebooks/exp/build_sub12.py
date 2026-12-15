"""Build the new submission from the adopted blend (relaxed rule §15).

Blend: 0.5 * ordinal + 0.5 * TabPFN, the decision rule of the delivery (argmax if
max prob >= 0.40, else median band, then the FAIXA_MINIMA floor).

This is the M1b candidate (+0.0056, 5/5 folds), adopted under the relaxed rule.
Adding the MOE was tested and rejected: 0.5*ordinal + 0.5*MOE gives -0.0092 with
0/5 folds, and 0.5/0.25/0.25 gives -0.0011 with 2/5.

Guards:
  - refuses to write unless exp_final_blend.json passes the relaxed adoption rule;
  - validates header, row count and RowId range against the official example;
  - checks that every test view is aligned with the test PID order.

Run: conda run -n daa python notebooks/exp/build_sub12.py
"""
import numpy as np
import pandas as pd

from delivery import (DATA_DIR, N_CLASSES, N_TEST, N_TRAIN, SUB_DIR, TARGET, adopt, blend, decide,
                      load_base, load_proba, read_result, submission_name, target, variant,
                      write_submission)

FICHEIRO = 'sub12_ordinal_tabpfn.csv'
VAR = 'ordinal + tabpfn 0.5'

res = read_result(DATA_DIR / 'exp_final_blend.json')
v = variant(res, VAR)
assert adopt(v['delta'], v['folds_ganhos']), f"nao passa a regra: {v}"

tr, te = load_base('339')
y, _ = target(tr)
fmin = te['FAIXA_MINIMA'].to_numpy().astype(int)
pid_te = te['PID'].to_numpy()
P = {
    'ordinal': load_proba(DATA_DIR / 'sub07_test_proba.npz', pid=pid_te),
    'tabpfn': load_proba(DATA_DIR / 'exp_tabpfn_test_proba.npz', pid=pid_te),
}
for k, p in P.items():
    assert p.shape == (N_TEST, N_CLASSES), (k, p.shape)

# A vista ordinal e a reproducao do NB03, nao o CSV entregue: dizer quanto diferem.
sub07 = pd.read_csv(SUB_DIR / 'sub07_ordinal_3modelos_mediana.csv')[TARGET].to_numpy()
repro = np.load(DATA_DIR / 'sub07_test_proba.npz')['previsoes']
print(f'vista ordinal = reproducao do NB03; difere da sub07 entregue em '
      f'{(repro != sub07).sum()} de {len(sub07)} linhas')

pred = decide(blend(P, {'ordinal': 0.5, 'tabpfn': 0.5}), fmin)
assert pred.min() >= 0 and pred.max() < N_CLASSES

nome = submission_name(FICHEIRO, pred)
caminho = write_submission(pred, nome)
sub = pd.read_csv(caminho)
print(f'escrito submissions/{nome}: {len(sub)} linhas')
print('OOF do blend:', {k: v[k] for k in ('f1', 'delta', 'folds_ganhos')})
print('distribuicao prevista (treino vs teste):')
dist = pd.DataFrame({'treino %': np.bincount(y, minlength=N_CLASSES) / N_TRAIN * 100,
                     'teste previsto %': np.bincount(pred, minlength=N_CLASSES) / N_TEST * 100}).round(1)
print(dist.T.to_string())
print(sub.head(3).to_string(index=False))
