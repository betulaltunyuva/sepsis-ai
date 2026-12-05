"""Training and prediction for the sequence models (GRU, causal Transformer).

Loss: hourly binary cross-entropy, with sepsis hours weighted by pos_weight.
Early stopping: stops when validation AUPRC has not improved for 3 epochs in a row; the best weights are used.
"""

import os
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from sepsisai.config import SEED
from sepsisai.deep import MODELS
from sepsisai.sequences import collate, make_batches

BATCH_SIZE = 64
MAX_EPOCHS = 20
PATIENCE = 3
POS_WEIGHT = 5.0
LR = 1e-3

torch.set_num_threads(os.cpu_count())


def predict(model, X, slices) -> np.ndarray:
    """A probability for every row; the output order is the row order."""
    model.eval()
    out = np.empty(len(X), dtype=np.float32)
    with torch.no_grad():
        for batch in make_batches(slices, 256, shuffle=False):
            xb, _, mb = collate(X, None, batch)
            prob = torch.sigmoid(model(xb)).numpy()
            for i, s in enumerate(batch):
                out[s] = prob[i, : s.stop - s.start]
    return out


def train(name, X_tr, y_tr, sl_tr, X_va, y_va, sl_va, seed: int = SEED):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MODELS[name](d_in=X_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(POS_WEIGHT), reduction="none")

    best, best_state, bad = -1.0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.time()
        model.train()
        total = 0.0
        for batch in make_batches(sl_tr, BATCH_SIZE, shuffle=True, rng=rng):
            xb, yb, mb = collate(X_tr, y_tr, batch)
            loss = (loss_fn(model(xb), yb) * mb).sum() / mb.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        val_ap = average_precision_score(y_va, predict(model, X_va, sl_va))
        print(f"  {name} epoch {epoch:2d}  loss={total:8.1f}  val AUPRC={val_ap:.4f}  ({time.time() - start:.0f} s)",
              flush=True)
        if val_ap > best:
            best, bad = val_ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, epoch
