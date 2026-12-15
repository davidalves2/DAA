"""Regularised variant of nn_embed.py, checkpointed by validation loss.

The 80-epoch curve showed the embedding net memorises the training fold in
~20 epochs (train loss at the label-smoothing floor, val loss U-shaped, min at
epochs 3-9) and the F1-best epoch has poor log loss (OOF 2.03). Changes:

  dropout 0.15 -> 0.30, weight decay 0.02 -> 0.10
  embedding dim floor 4 (was 1 for binaries) and NO weight decay on embeddings
  EPOCHS 25 (OneCycle sized for 25, schedule completes)
  checkpoint = lowest validation loss (also logs val macro-F1 per epoch)

Original docstring:
Three changes over nn_modern.py:

1. Categoricals get embeddings instead of being fed as continuous codes. The
   339 base encodes 22 nominals as one-hot blocks and the remaining categoricals
   (ordinal/binary) as ordered integers with -1/-2/-3 sentinels. That makes -2
   look like "twice as small as -1" to a net. Here every object column of
   train_nb01 becomes one embedding (sentinels are their own category), and the
   one-hot blocks are dropped from the numeric block to avoid duplication.
2. Missingness is handled for a net, not for trees: -2/-3 stay a category in the
   embeddings, and the 10 chi-square-selected missing indicators (M2, the only
   MIA variant that passed the flat gate) join the numeric block per fold.
3. The schedule is consistent: OneCycle is sized for the full EPOCHS horizon and
   early stopping cannot truncate it (patience = EPOCHS), so the cosine always
   anneals; the best epoch is checkpointed by validation macro-F1.

Numeric block: 339 base minus the nominal one-hot blocks, robust-scaled
(median/IQR + soft clip at +-5) inside the fold, plus the top-12 engineered
features and the 10 indicators.

Scale on the GPU box: NN_DEVICE=cuda NN_H=512 NN_BLOCKS=3 NN_EPOCHS=300 ...

Run: conda run -n daa python notebooks/exp/nn_embed_reg.py
"""
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

from features_20 import TOP12, build_20

DATA = 'data'
DEVICE = os.environ.get('NN_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
H = int(os.environ.get('NN_H', 256))
BLOCKS = int(os.environ.get('NN_BLOCKS', 2))
EPOCHS = int(os.environ.get('NN_EPOCHS', 25))
BS, LR, WD, DROP, K = 256, 4e-3, 0.10, 0.30, 10
torch.set_num_threads(4)

NOMINAIS = ['REGION', 'NUTS2_AG', 'BIRTHPLACE_COD', 'BIRTHPLACEFATH_COD', 'BIRTHPLACEMOTH_COD',
            'CITIZEN_COD', 'MARSTALEGAL', 'MAINSTAT', 'JOBSTAT_COD', 'JOBISCO_COD', 'LOCNACE_COD',
            'HHTYPE', 'IN5', 'IN14', 'IN16', 'IN17', 'IN21', 'IN22', 'IN44', 'IN49', 'IN62', 'IC2']

tr = pd.read_csv(f'{DATA}/train_nb02_339.csv')
nb1 = pd.read_csv(f'{DATA}/train_nb01.csv', keep_default_na=False, na_values=[''])
assert (nb1['PID'].to_numpy() == tr['PID'].to_numpy()).all()
y = tr['AGE_RANGE'].to_numpy().astype(int)
fmin = tr['FAIXA_MINIMA'].to_numpy().astype(int)

CAT = [c for c in nb1.columns if c not in ('PID', 'AGE_RANGE')
       and not pd.api.types.is_numeric_dtype(nb1[c])]
VOCAB = [sorted(nb1[c].unique()) for c in CAT]
CARD = [len(v) + 1 for v in VOCAB]  # +1 unknown
CODES = np.column_stack([
    pd.Categorical(nb1[c], categories=v).codes for c, v in zip(CAT, VOCAB)])
assert CODES.min() >= -1
CODES = np.where(CODES < 0, np.array([len(v) for v in VOCAB]), CODES).astype(np.int64)

base_cols = [c for c in tr.columns if c not in ('PID', 'AGE_RANGE')]
dummy = [c for c in base_cols if any(c.startswith(n + '_') for n in NOMINAIS)]
ORD = [c for c in CAT if c not in NOMINAIS]
NUM = [c for c in base_cols if c not in dummy and c not in ORD]
ORD_BASE = [c for c in ORD if c in base_cols]  # 6 ordinals were dropped in NB02
assert len(dummy) + len(NUM) + len(ORD_BASE) == len(base_cols), (len(dummy), len(NUM), len(ORD_BASE))
assert len(ORD) + len(NOMINAIS) == len(CAT)
XN = tr[NUM].to_numpy(np.float64)
XENG = build_20(tr)[TOP12].to_numpy(np.float64)
nanmask = np.isin(tr[base_cols].to_numpy(np.float64), [-2, -3])
cols_nan = np.flatnonzero(nanmask.any(axis=0))
print(f'{len(CAT)} categoricals -> embeddings | numeric {XN.shape[1]} + top12 '
      f'| {len(dummy)} dummies dropped | {len(cols_nan)} columns with -2/-3', flush=True)


def top_chi2(idx):
    p = []
    for j in cols_nan:
        ind = nanmask[idx, j].astype(int)
        if ind.sum() < 30 or ind.sum() > len(idx) - 30:
            continue
        tab = np.zeros((2, 16))
        np.add.at(tab, (ind, y[idx]), 1)
        p.append((stats.chi2_contingency(tab + 0.5)[1], j))
    p.sort()
    return [j for _, j in p[:K]]


def robust_fit(Z):
    med = np.median(Z, axis=0)
    iqr = np.percentile(Z, 75, axis=0) - np.percentile(Z, 25, axis=0)
    bad = iqr < 1e-9
    iqr[bad] = Z.std(axis=0)[bad] + 1e-9
    return med, iqr


def robust_apply(Z, med, iqr):
    return 5 * np.tanh(((Z - med) / iqr) / 5)


class Block(nn.Module):
    def __init__(self, d, drop):
        super().__init__()
        self.bn1, self.bn2 = nn.BatchNorm1d(d), nn.BatchNorm1d(d)
        self.fc1, self.fc2 = nn.Linear(d, d), nn.Linear(d, d)
        self.drop = nn.Dropout(drop)
        for fc in (self.fc1, self.fc2):
            nn.init.kaiming_normal_(fc.weight, nonlinearity='linear')
            nn.init.zeros_(fc.bias)

    def forward(self, x):
        h = self.drop(nn.functional.selu(self.bn1(self.fc1(x))))
        h = self.drop(self.bn2(self.fc2(h)))
        return nn.functional.selu(x + h)


class Net(nn.Module):
    def __init__(self, n_num, card, h, blocks, drop):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(c, min(8, max(4, (c + 1) // 2))) for c in card])
        d = n_num + sum(e.embedding_dim for e in self.emb)
        self.inp = nn.Linear(d, h)
        self.bn0 = nn.BatchNorm1d(h)
        self.blocks = nn.Sequential(*[Block(h, drop) for _ in range(blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(h), nn.SELU(), nn.Linear(h, 16))
        nn.init.kaiming_normal_(self.inp.weight, nonlinearity='linear')
        nn.init.zeros_(self.inp.bias)
        nn.init.xavier_uniform_(self.head[2].weight)
        nn.init.zeros_(self.head[2].bias)

    def forward(self, xn, xc):
        e = [emb(xc[:, i]) for i, emb in enumerate(self.emb)]
        x = torch.cat([xn] + e, 1)
        return self.head(self.blocks(nn.functional.selu(self.bn0(self.inp(x)))))


def treinar(Xn, Xc, ya, Vn, Vc, yv, floor, seed):
    torch.manual_seed(seed)
    pesos = compute_class_weight('balanced', classes=np.arange(16), y=ya)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(pesos, dtype=torch.float32, device=DEVICE),
                               label_smoothing=0.1)
    model = Net(Xn.shape[1], CARD, H, BLOCKS, DROP).to(DEVICE)
    emb_params = list(model.emb.parameters())
    other = [p for p in model.parameters() if not any(p is q for q in emb_params)]
    dec = [p for p in other if p.ndim > 1]
    nod = [p for p in other if p.ndim <= 1]
    opt = torch.optim.AdamW([{'params': dec, 'weight_decay': WD},
                             {'params': nod, 'weight_decay': 0.0},
                             {'params': emb_params, 'weight_decay': 0.0}],
                            lr=LR, betas=(0.9, 0.95))
    tn, tc = torch.tensor(Xn, dtype=torch.float32), torch.tensor(Xc)
    yt = torch.tensor(ya, dtype=torch.long)
    vn, vc = torch.tensor(Vn, dtype=torch.float32), torch.tensor(Vc)
    yvt = torch.tensor(yv, dtype=torch.long)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=LR, total_steps=EPOCHS * math.ceil(len(tn) / BS), pct_start=0.1)
    melhor, estado, melhor_f1, melhor_ep = 1e9, None, -1.0, 0
    hist = {'train': [], 'val': [], 'f1': []}
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(tn))
        tot, nb = 0.0, 0
        for i in range(0, len(tn) - BS + 1, BS):
            idx = perm[i:i + BS]
            opt.zero_grad()
            loss = crit(model(tn[idx].to(DEVICE), tc[idx].to(DEVICE)), yt[idx].to(DEVICE))
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
            nb += len(idx)
        model.eval()
        with torch.no_grad():
            vlogits = model(vn.to(DEVICE), vc.to(DEVICE))
            vloss = crit(vlogits, yvt.to(DEVICE)).item()
            pred = vlogits.argmax(1).cpu().numpy()
        hist['train'].append(round(tot / nb, 4))
        hist['val'].append(round(vloss, 4))
        f = f1_score(yv, np.maximum(pred, floor), average='macro')
        hist['f1'].append(round(float(f), 4))
        if vloss < melhor:
            melhor, melhor_f1, melhor_ep = vloss, f, ep + 1
            estado = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(DEVICE) for k, v in estado.items()})
    model.eval()
    return model, melhor_f1, melhor, melhor_ep, hist


res = {'config': {'H': H, 'blocks': BLOCKS, 'epochs': EPOCHS, 'batch': BS, 'lr': LR,
                  'wd': WD, 'dropout': DROP, 'label_smoothing': 0.1, 'device': DEVICE,
                  'embeddings': len(CAT), 'numeric': int(XN.shape[1] + XENG.shape[1]),
                  'indicators': K, 'early_stop': 'disabled, schedule completes',
                  'checkpoint': 'lowest validation loss', 'emb_dim_floor': 4, 'emb_wd': 0.0},
       'por_fold': []}
P = np.zeros((len(y), 16))
t0 = time.time()
for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(XN, y)):
    at, av = train_test_split(a, test_size=0.1, stratify=y[a], random_state=7)
    sel = top_chi2(a)
    med, iqr = robust_fit(np.column_stack([XN[at], XENG[at], nanmask[at][:, sel]]))
    prep = lambda idx: (robust_apply(np.column_stack(
        [XN[idx], XENG[idx], nanmask[idx][:, sel]]), med, iqr), CODES[idx])
    Xt, Ct = prep(at)
    Xv, Cv = prep(av)
    Xb, Cb = prep(b)
    model, fval, vloss_best, ep_best, hist = treinar(
        Xt, Ct, y[at], Xv, Cv, y[av], fmin[av], seed=42 + k)
    with torch.no_grad():
        logits = model(torch.tensor(Xb, dtype=torch.float32, device=DEVICE),
                       torch.tensor(Cb).to(DEVICE))
        P[b] = torch.softmax(logits, 1).cpu().numpy()
    f = float(f1_score(y[b], np.maximum(P[b].argmax(1), fmin[b]), average='macro'))
    res['por_fold'].append({'fold': k, 'val': round(float(fval), 4), 'test': round(f, 4),
                            'best_epoch': ep_best, 'best_val_loss': round(vloss_best, 4),
                            'loss_train': hist['train'], 'loss_val': hist['val'],
                            'f1': hist['f1']})
    print(f'fold {k}: val {fval:.4f} | test {f:.4f} | best ep {ep_best} '
          f'(val loss {vloss_best:.3f}) | loss {hist["train"][0]:.3f}->{hist["train"][-1]:.3f} '
          f'| val loss {hist["val"][0]:.3f}->{hist["val"][-1]:.3f} ({time.time() - t0:.0f}s)',
          flush=True)

f = float(f1_score(y, np.maximum(P.argmax(1), fmin), average='macro'))
res['macro_f1'] = round(f, 4)
res['refs'] = {'sklearn_mlp': 0.4290, 'nn_embed_80ep': 0.4221, 'nn_modern': 0.4087,
               'xgb_flat_351': 0.4821}
print(json.dumps(res, indent=2), flush=True)
np.savez_compressed(f'{DATA}/exp_nn_embed_reg_oof.npz', proba=P, y=y)
json.dump(res, open(f'{DATA}/exp_nn_embed_reg.json', 'w'), indent=2)
