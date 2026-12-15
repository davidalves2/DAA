"""Kumo Tabular (NVIDIA) on the DAA table — foundation-model baseline.

Package: structured-data-models 0.3.0 (installed into `daa`; the install added
only this package and pyarrow). Weights: nvidia/Kumo-Tabular, OpenMDW-1.1,
downloaded on first use.

Setup: 31 columns (top-28 by |Spearman| + 5 derived), 2 000 stratified context
rows from the training side, the full NB18 holdout (2 193) as query,
KumoTabular(size='small'), one estimator, CPU.

Two traps, both handled here:
  - the probability columns come back in a rotated order (12,13,14,15,0,1,...),
    so argmax must be taken after sorting columns by class name;
  - memory: 2 000 context rows use ~6.9 GB RSS, the ceiling of this machine.
    The full 8 769-row context (Kumo's intended regime) is not runnable here.

Run: conda run -n daa python notebooks/exp/kumo_tabular.py
"""
import resource
import time

import numpy as np
import pandas as pd
import torch

import sdm
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

DATA = 'data'
tr = pd.read_csv(f'{DATA}/train_nb02_339.csv')
y = tr['AGE_RANGE'].to_numpy().astype(int)
z = np.load(f'{DATA}/nb18_split.npz')
itr, ite = z['itr'], z['ite']

prof = pd.read_csv(f'{DATA}/corr_profile_target.csv')
top = [c for c in prof.sort_values('abs_rho', ascending=False).feature if c in tr.columns][:28]
cols = list(dict.fromkeys(top + ['IDADE_MINIMA', 'N_DIFICULDADES', 'N_DOENCAS', 'IMC',
                                 'N_NAO_APLICAVEL']))
ctx, _ = train_test_split(itr, train_size=2000, stratify=y[itr], random_state=42)
print(f'{len(cols)} colunas | contexto {len(ctx)} | query {len(ite)}', flush=True)

df = tr[cols].copy()
df['target'] = pd.Categorical(y)
table = sdm.TableTensor.from_pandas(df=df, stypes=sdm.infer_stypes(
    df, overrides={'target': 'categorical'}), device='cpu')

t0 = time.time()
model = sdm.models.KumoTabular(task='classification', size='small', device='cpu')
probs = model(x_context=table[ctx].drop_columns('target'),
              y_context=table[ctx, 'target'],
              x_query=table[ite].drop_columns('target'),
              num_estimators=1,
              generator=torch.Generator(device='cpu').manual_seed(0))
pdf = probs.to_pandas()
ordem = sorted(pdf.columns, key=lambda c: int(c))
P = pdf[ordem].to_numpy()
pred = P.argmax(1)
f = f1_score(y[ite], pred, average='macro')
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
print(f'kumo small 31c ctx2000: macro-F1 {f:.4f} | {time.time() - t0:.0f}s | RSS {rss:.2f} GB',
      flush=True)
np.savez_compressed(f'{DATA}/exp_kumo_holdout.npz', proba=P, idx=ite, ctx=ctx)
