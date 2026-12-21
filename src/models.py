"""Models, loss functions, training loop, metrics and threshold selection."""
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from torch import nn

FPR_CAP = 0.005  # at most 5 false alarms per 1,000 benign flows on Validation


def load_splits(cache):
    z = np.load(f"{cache}/splits.npz")
    return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ preprocessing
def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_preprocessor():
    """Median imputer and scaler; .fit() is only ever called on Train."""
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("log", FunctionTransformer(signed_log)),
                     ("scale", StandardScaler())])


# ------------------------------------------------------------------ PyTorch MLP
class ResidualBlock(nn.Module):
    """Pre-activation bottleneck: x + Dropout(W2 GELU(BN(W1 GELU(BN(x)))))."""

    def __init__(self, width, bottleneck, dropout):
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm1d(width), nn.GELU(), nn.Linear(width, bottleneck),
            nn.BatchNorm1d(bottleneck), nn.GELU(), nn.Linear(bottleneck, width),
            nn.Dropout(dropout))

    def forward(self, x):
        return x + self.body(x)


class ResidualMLP(nn.Module):
    def __init__(self, n_in, width=128, bottleneck=64, blocks=2, dropout=0.15, block=ResidualBlock):
        super().__init__()
        self.stem = nn.Linear(n_in, width)
        self.blocks = nn.Sequential(*[block(width, bottleneck, dropout)
                                      for _ in range(blocks)])
        self.head = nn.Sequential(nn.BatchNorm1d(width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x))).squeeze(-1)


def focal_loss(logits, y, alpha=0.75, gamma=2.0):
    ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * y + (1 - p) * (1 - y)
    at = alpha * y + (1 - alpha) * (1 - y)
    return (at * (1 - pt) ** gamma * ce).mean()


@torch.no_grad()
def mlp_scores(model, X, batch=65536):
    model.eval()
    X = torch.as_tensor(X)
    return torch.cat([torch.sigmoid(model(b)) for b in X.split(batch)]).numpy()


def train_mlp(X, y, Xv, yv, lr=1e-3, weight_decay=1e-4, loss="wbce", seed=42,
              epochs=25, patience=6, batch=4096, verbose=False,
              block=ResidualBlock, cosine=True):
    """AdamW + cosine annealing; early stopping on validation PR-AUC, best checkpoint restored."""
    torch.manual_seed(seed)
    model = ResidualMLP(X.shape[1], block=block)
    X, yt = torch.as_tensor(X), torch.as_tensor(y, dtype=torch.float32)
    Xv, yvt = torch.as_tensor(Xv), torch.as_tensor(yv, dtype=torch.float32)
    pos_weight = (yt == 0).sum() / (yt == 1).sum()
    crit = (nn.BCEWithLogitsLoss(pos_weight=pos_weight) if loss == "wbce" else focal_loss)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = len(X) // batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait, hist = -1.0, None, 0, []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X), generator=gen)  # order of Train rows only
        total = 0.0
        for i in range(steps):
            idx = perm[i * batch:(i + 1) * batch]
            opt.zero_grad(set_to_none=True)
            out = crit(model(X[idx]), yt[idx])
            out.backward()
            opt.step()
            if cosine:
                sched.step()
            total += out.item()
        model.eval()
        with torch.no_grad():
            logit = torch.cat([model(b) for b in Xv.split(65536)])
            vloss = crit(logit, yvt).item()
        ap = average_precision_score(yv, logit.numpy())
        hist.append(dict(epoch=ep, train_loss=total / steps, val_loss=vloss, val_pr_auc=ap))
        if verbose:
            print(hist[-1], flush=True)
        if ap > best + 1e-5:
            best, best_state, wait = ap, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist


# ------------------------------------------------------------------ baselines
def make_lr(C):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=400, tol=1e-3)


def make_hgb(max_depth, min_samples_leaf, learning_rate, seed=42):
    # built-in early stopping would hold out random Train rows, so it is switched off
    return HistGradientBoostingClassifier(
        max_iter=200, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
        learning_rate=learning_rate, class_weight="balanced",
        early_stopping=False, random_state=seed)


# ------------------------------------------------------------------ metrics
def sweep(y, s):
    """Precision, recall, FPR and F1 for every distinct cut-off (flag if score >= t)."""
    o = np.argsort(-s, kind="stable")
    ys, ss = y[o].astype("int64"), s[o]
    last = np.r_[np.diff(ss) != 0, True]
    tp, fp = np.cumsum(ys)[last], np.cumsum(1 - ys)[last]
    rec, fpr, prec = tp / ys.sum(), fp / (1 - ys).sum(), tp / (tp + fp)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return ss[last], prec, rec, fpr, f1


def pick_threshold(y, s, cap=FPR_CAP):
    """Highest validation F1 among the cut-offs whose validation FPR is <= cap."""
    t, _, _, fpr, f1 = sweep(y, s)
    return float(t[np.argmax(np.where(fpr <= cap, f1, -1))])


def evaluate(y, s, t):
    p = (s >= t).astype("int8")
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return dict(pr_auc=average_precision_score(y, s), precision=tp / max(tp + fp, 1),
                recall=tp / (tp + fn), macro_f1=f1_score(y, p, average="macro"),
                weighted_f1=f1_score(y, p, average="weighted"), fpr=fp / (fp + tn),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def latency(fn, X, n=1000, reps=60):
    """Median wall-clock ms to score one batch of 1,000 flows."""
    fn(X[:n])
    out = []
    for r in range(reps):
        b = X[r * n:(r + 1) * n]
        t = time.perf_counter()
        fn(b)
        out.append((time.perf_counter() - t) * 1e3)
    return float(np.median(out))
