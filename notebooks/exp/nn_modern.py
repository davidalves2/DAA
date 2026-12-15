"""Modern tabular neural net (ResNet-style) for the 16-class target.

Everything the plain MLP was missing, in one model:

  preprocessing  robust scaling (median / IQR) + soft clip at +-5, fitted inside
                 the fold only
  architecture   351 -> H (BatchNorm) -> 2 residual blocks
                 [BN -> Linear(H,H) -> SELU -> Dropout -> Linear(H,H) -> Dropout]
                 + skip -> SELU, then BN -> SELU -> Linear(H,16)
  optimisation   AdamW, betas (0.9, 0.95), weight decay 0.02 on matrices only,
                 OneCycle schedule (10% warmup, cosine to 0)
  loss           cross-entropy, label smoothing 0.1, balanced class weights
                 (weights kept: the metric is macro-F1)
  early stop     patience 30 epochs on validation macro-F1, best state restored

Scale on the GPU box: NN_H=512 NN_BLOCKS=3 NN_EPOCHS=300 python ...
Device: cuda when available, else cpu; NN_DEVICE overrides.

References: docs/pesquisa_mlp_tabular.md (RealMLP recipe, dropout/schedule/
label-smoothing deltas), Gorishniy et al. 2021 (residual blocks on tabular).

Fixes (14 dez 2026): val uses the same FAIXA_MINIMA floor as test reporting,
val fraction 10% -> 20% (early-stop signal was ~0.02 SE), features 339+TOP12
-> 339+20 (TOP12 was pre-selected on this same CV in combo_oof.py).
Smoke test: 0.4105 at 2 epochs (PL8 net needed 150 epochs for 0.4212).

Run: conda run -n daa python notebooks/exp/nn_modern.py
"""
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_class_weight

from features_20 import build_20

DATA = 'data'
DEVICE = os.environ.get('NN_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
H = int(os.environ.get('NN_H', 256))
BLOCKS = int(os.environ.get('NN_BLOCKS', 2))
EPOCHS = int(os.environ.get('NN_EPOCHS', 150))
BS, LR, WD, DROP, PATIENCE = 256, 4e-3, 0.02, 0.15, 30
torch.set_num_threads(4)

tr = pd.read_csv(f'{DATA}/train_nb02_339.csv')
y = tr['AGE_RANGE'].to_numpy().astype(int)
fmin = tr['FAIXA_MINIMA'].to_numpy().astype(int)
COLS = [c for c in tr.columns if c not in ('PID', 'AGE_RANGE')]
# TOP12 was ranked by XGB gain in combo_screen.py on the same CV and only
# confirmed in combo_oof.py, so reusing it here is mild selection optimism.
X = np.column_stack([tr[COLS].to_numpy(float),
                     build_20(tr).to_numpy(float)]).astype(np.float64)


def robust_fit(Xa):
    med = np.median(Xa, axis=0)
    iqr = np.percentile(Xa, 75, axis=0) - np.percentile(Xa, 25, axis=0)
    iqr[iqr < 1e-9] = Xa.std(axis=0)[iqr < 1e-9] + 1e-9
    return med, iqr


def robust_apply(Z, med, iqr):
    Z = (Z - med) / iqr
    return 5 * np.tanh(Z / 5)  # smooth clip: identity near 0, saturates at +-5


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
    def __init__(self, n_in, h, blocks, drop):
        super().__init__()
        self.inp = nn.Linear(n_in, h)
        self.bn0 = nn.BatchNorm1d(h)
        self.blocks = nn.Sequential(*[Block(h, drop) for _ in range(blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(h), nn.SELU(), nn.Linear(h, 16))
        nn.init.kaiming_normal_(self.inp.weight, nonlinearity='linear')
        nn.init.zeros_(self.inp.bias)
        nn.init.xavier_uniform_(self.head[2].weight)
        nn.init.zeros_(self.head[2].bias)

    def forward(self, x):
        return self.head(self.blocks(nn.functional.selu(self.bn0(self.inp(x)))))


def treinar(Xa, ya, Xv, yv, seed, fmin_v=None):
    torch.manual_seed(seed)
    pesos = compute_class_weight('balanced', classes=np.arange(16), y=ya)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(pesos, dtype=torch.float32,
                                                   device=DEVICE),
                               label_smoothing=0.1)
    model = Net(Xa.shape[1], H, BLOCKS, DROP).to(DEVICE)
    dec = [p for p in model.parameters() if p.ndim > 1]
    nod = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{'params': dec, 'weight_decay': WD},
                             {'params': nod, 'weight_decay': 0.0}],
                            lr=LR, betas=(0.9, 0.95))
    xa = torch.tensor(Xa, dtype=torch.float32, device=DEVICE)
    ya_t = torch.tensor(ya, dtype=torch.long, device=DEVICE)
    xv = torch.tensor(Xv, dtype=torch.float32, device=DEVICE)
    steps = math.ceil(len(xa) / BS)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * steps,
                                                pct_start=0.1)
    melhor, estado, espera, melhor_ep = -1.0, None, 0, 0
    hist_loss, hist_val = [], []
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(xa), device=DEVICE)
        tot, nb = 0.0, 0
        for i in range(0, len(xa) - BS + 1, BS):  # drop_last avoids BN on size 1
            idx = perm[i:i + BS]
            opt.zero_grad()
            loss = crit(model(xa[idx]), ya_t[idx])
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
            nb += len(idx)
        model.eval()
        with torch.no_grad():
            pred = model(xv).argmax(1).cpu().numpy()
            if fmin_v is not None:  # same FAIXA_MINIMA floor as test reporting
                pred = np.maximum(pred, fmin_v)
            f = f1_score(yv, pred, average='macro')
        hist_loss.append(round(tot / max(nb, 1), 4))
        hist_val.append(round(float(f), 4))
        if f > melhor + 1e-4:
            melhor, espera, melhor_ep = f, 0, ep
            estado = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            espera += 1
            if espera >= PATIENCE:
                break
    model.load_state_dict({k: v.to(DEVICE) for k, v in estado.items()})
    model.eval()
    return model, melhor, ep + 1, {'loss': hist_loss, 'val': hist_val,
                                   'best_ep': melhor_ep}


def graficos(hists, y_true, y_pred, out_curvas, out_diag):
    """Loss/val curves per fold + OOF diagnostics. Local import: headless-safe."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, f1_score as f1

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for h in hists:
        e = range(1, len(h['loss']) + 1)
        ax[0].plot(e, h['loss'], alpha=0.35)
        ax[1].plot(e, h['val'], alpha=0.35)
    m = max(map(len, hists))
    loss_m = [np.mean([h['loss'][i] for h in hists if len(h['loss']) > i]) for i in range(m)]
    val_m = [np.mean([h['val'][i] for h in hists if len(h['val']) > i]) for i in range(m)]
    ax[0].plot(range(1, m + 1), loss_m, lw=2, label='mean 5 folds')
    ax[1].plot(range(1, m + 1), val_m, lw=2, label='mean 5 folds')
    ax[0].set(xlabel='epoch', ylabel='train CE loss', title='Train loss per fold')
    ax[1].set(xlabel='epoch', ylabel='val macro-F1 (floor)',
              title='Val macro-F1 per fold')
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_curvas, dpi=110)
    plt.close(fig)

    f1c = f1(y_true, y_pred, average=None)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(16)))
    cmn = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].bar(range(16), f1c)
    ax[0].set(xlabel='class', ylabel='OOF F1',
              title=f'Per-class F1 (macro {f1c.mean():.4f})')
    im = ax[1].imshow(cmn, vmin=0, vmax=1)
    ax[1].set(xlabel='predicted', ylabel='true', title='Confusion (row-norm)')
    fig.colorbar(im, ax=ax[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_diag, dpi=110)
    plt.close(fig)


def main():
    res = {'config': {'H': H, 'blocks': BLOCKS, 'epochs': EPOCHS, 'batch': BS, 'lr': LR,
                      'wd': WD, 'dropout': DROP, 'label_smoothing': 0.1,
                      'device': DEVICE, 'features': int(X.shape[1]),
                      'val_floor': True, 'val_frac': 0.2, 'feats': '339+20'},
           'por_fold': []}
    P = np.zeros((len(y), 16))
    hists = []
    t0 = time.time()
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
        # 20% val: ~1600 rows, halves the SE of the early-stop signal vs 10%.
        at, av = train_test_split(a, test_size=0.2, stratify=y[a], random_state=7)
        med, iqr = robust_fit(X[at])
        model, fval, eps, hist = treinar(robust_apply(X[at], med, iqr), y[at],
                                        robust_apply(X[av], med, iqr), y[av], seed=42 + k,
                                        fmin_v=fmin[av])
        hists.append(hist)
        with torch.no_grad():
            Zb = robust_apply(X[b], med, iqr)
            logits = model(torch.tensor(Zb, dtype=torch.float32, device=DEVICE))
            P[b] = torch.softmax(logits, 1).cpu().numpy()
        f = float(f1_score(y[b], np.maximum(P[b].argmax(1), fmin[b]), average='macro'))
        res['por_fold'].append({'fold': k, 'val': round(float(fval), 4),
                                'test': round(f, 4), 'epochs': eps})
        print(f'fold {k}: val {fval:.4f} | test {f:.4f} | {eps} ep '
              f'({time.time() - t0:.0f}s)', flush=True)

    f = float(f1_score(y, np.maximum(P.argmax(1), fmin), average='macro'))
    res['macro_f1'] = round(f, 4)
    res['refs'] = {'sklearn_mlp': 0.4290, 'pl8_torch': 0.4212, 'xgb_flat_351': 0.4821}
    res['progresso_vs_mlp'] = round(f - 0.4290, 4)
    print(json.dumps(res, indent=2), flush=True)
    np.savez_compressed(f'{DATA}/exp_nn_modern_oof.npz', proba=P, y=y)
    json.dump(res, open(f'{DATA}/exp_nn_modern.json', 'w'), indent=2)
    json.dump(hists, open(f'{DATA}/exp_nn_modern_hist.json', 'w'))
    yp = np.maximum(P.argmax(1), fmin)
    graficos(hists, y, yp, 'docs/fig_nn_modern_curves.png',
             'docs/fig_nn_modern_diag.png')
    print('figs: docs/fig_nn_modern_curves.png docs/fig_nn_modern_diag.png',
          flush=True)
    return res


if __name__ == '__main__':
    main()
