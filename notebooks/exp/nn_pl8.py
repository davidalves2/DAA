"""PL8-style PyTorch MLP for the 16-class target.

Follows the design of /home/rui/Documents/MIA-1/DAA/PL8 (slides + notebooks):
nn.Module with a Linear+ReLU funnel, Kaiming init for the hidden layers and
Xavier for the output, CrossEntropyLoss with class weights, Adam, DataLoader,
a train/validation split for early stopping. Unlike the course notebooks, the
Softmax is *not* applied inside the network (CrossEntropyLoss expects logits),
and the init is actually implemented.

Input: 339 base + top-12 engineered (351), standardised inside each fold.
Same 5 folds/seed as every other OOF. Output: 5-fold OOF probabilities.

Run: conda run -n daa python notebooks/exp/nn_pl8.py
"""
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from features_20 import TOP12, build_20

DATA = 'data'
torch.set_num_threads(4)

tr = pd.read_csv(f'{DATA}/train_nb02_339.csv')
y = tr['AGE_RANGE'].to_numpy().astype(int)
fmin = tr['FAIXA_MINIMA'].to_numpy().astype(int)
COLS = [c for c in tr.columns if c not in ('PID', 'AGE_RANGE')]
X = np.column_stack([tr[COLS].to_numpy(float),
                     build_20(tr)[TOP12].to_numpy(float)]).astype(np.float32)


class MLP(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, n_out),
        )
        nn.init.kaiming_normal_(self.net[0].weight, nonlinearity='relu')
        nn.init.kaiming_normal_(self.net[2].weight, nonlinearity='relu')
        nn.init.xavier_uniform_(self.net[4].weight)
        for layer in (self.net[0], self.net[2], self.net[4]):
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.net(x)


def treinar(Xa, ya, Xv, yv, epochs=150, patience=15, bs=256, lr=1e-3):
    pesos = compute_class_weight('balanced', classes=np.arange(16), y=ya)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(pesos, dtype=torch.float32))
    model = MLP(Xa.shape[1], 16)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    xa = torch.tensor(Xa)
    ya_t = torch.tensor(ya, dtype=torch.long)
    xv = torch.tensor(Xv)
    yv_t = torch.tensor(yv, dtype=torch.long)
    melhor, melhor_estado, sem_melhor = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xa))
        for i in range(0, len(xa), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = crit(model(xa[idx]), ya_t[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(xv).argmax(1)
        f = f1_score(yv, pred.numpy(), average='macro')
        if f > melhor:
            melhor, melhor_estado, sem_melhor = f, {k: v.clone() for k, v in
                                                    model.state_dict().items()}, 0
        else:
            sem_melhor += 1
            if sem_melhor >= patience:
                break
    model.load_state_dict(melhor_estado)
    model.eval()
    return model, melhor, ep + 1


P = np.zeros((len(y), 16))
res = {'config': 'PL8: 351-128-64-16, Kaiming/Xavier, CEL weights, Adam 1e-3, bs256, early stop'}
t0 = time.time()
for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
    at, av = train_test_split(a, test_size=0.1, stratify=y[a], random_state=7)
    sc = StandardScaler().fit(X[at])
    model, fval, eps = treinar(sc.transform(X[at]).astype(np.float32), y[at],
                               sc.transform(X[av]).astype(np.float32), y[av])
    with torch.no_grad():
        logits = model(torch.tensor(sc.transform(X[b]).astype(np.float32)))
        P[b] = torch.softmax(logits, 1).numpy()
    pred = np.maximum(P[b].argmax(1), fmin[b])
    print(f'fold {k}: val {fval:.4f} | test fold {f1_score(y[b], pred, average="macro"):.4f} '
          f'| {eps} ep ({time.time() - t0:.0f}s)', flush=True)

pred = np.maximum(P.argmax(1), fmin)
f = float(f1_score(y, pred, average='macro'))
res.update({'macro_f1': round(f, 4),
            'por_fold': [round(float(f1_score(y[b], np.maximum(P[b].argmax(1), fmin[b]),
                                              average='macro')), 4)
                         for _, b in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)]})
print('PL8 MLP OOF:', res, flush=True)
np.savez_compressed(f'{DATA}/exp_nn_pl8_oof.npz', proba=P, y=y)
json.dump(res, open(f'{DATA}/exp_nn_pl8.json', 'w'), indent=2)
