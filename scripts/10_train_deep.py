"""Derin öğrenme: GRU ve nedensel Transformer, ayrıca LightGBM + GRU ortalaması.

Değerlendirme 4. haftayla aynı: val'de erken durdurma + eşik, test'te rapor.
  internal                -> iki hastane karışık
  same_hospital/external  -> A'da eğitilen aynı model, A test ve B hastanesinde

Kayıp fonksiyonu: saatlik ikili çapraz entropi (sepsis saatlerine pos_weight ile ağırlık).
Erken durdurma: val setinde AUPRC 3 epoch üst üste iyileşmezse durur, en iyi ağırlıklar kullanılır.

Çıktı: reports/results/05_metrics.json, models/{gru,transformer}_{internal,external}.pt
Çalıştırma:  python scripts/10_train_deep.py   (CPU'da ~30-60 dk)
"""

import json
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from sepsisai.config import DATASET_PARQUET, FEATURES_PARQUET, LABEL, MODELS_DIR, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.deep import MODELS
from sepsisai.metrics import best_threshold, evaluate
from sepsisai.sequences import Normalizer, build_inputs, collate, make_batches, patient_slices

RESULTS_DIR = REPORTS_DIR / "results"
BATCH_SIZE = 64
MAX_EPOCHS = 20
PATIENCE = 3
POS_WEIGHT = 5.0
LR = 1e-3

torch.set_num_threads(os.cpu_count())


def predict(model, X, slices) -> np.ndarray:
    """Her satır için olasılık; çıktı sırası satır sırasıyla aynı."""
    model.eval()
    out = np.empty(len(X), dtype=np.float32)
    with torch.no_grad():
        for batch in make_batches(slices, 256, shuffle=False):
            xb, _, mb = collate(X, None, batch)
            prob = torch.sigmoid(model(xb)).numpy()
            for i, s in enumerate(batch):
                out[s] = prob[i, : s.stop - s.start]
    return out


def train(name, X_tr, y_tr, sl_tr, X_va, y_va, sl_va):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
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
        print(f"  {name} epoch {epoch:2d}  kayıp={total:8.1f}  val AUPRC={val_ap:.4f}  ({time.time() - start:.0f} sn)",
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


def lgbm_scores(setup: str, rows: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """4. haftada kaydedilen LightGBM modelinin val/test tahminleri (ortalama modeli için).
    Özellik tablosu büyük olduğu için sadece burada okunur ve iş bitince bellekten çıkar."""
    text = (MODELS_DIR / f"lgbm_{setup}.txt").read_text(encoding="utf-8")
    booster = lgb.Booster(model_str=text)
    features = pd.read_parquet(FEATURES_PARQUET, columns=booster.feature_name())
    return {k: booster.predict(features.loc[r]) for k, r in rows.items()}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main() -> None:
    raw = pd.read_parquet(DATASET_PARQUET)
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")
    inputs = build_inputs(raw)
    split = raw["patient_id"].map(splits["split"]).to_numpy()
    hosp = raw["hospital"].astype(str).to_numpy()
    y_all = raw[LABEL].to_numpy(dtype=np.float32)
    pids = raw["patient_id"].to_numpy()

    a_tr, a_va = (hosp == "A") & (split == "train"), (hosp == "A") & (split == "val")
    trainings = {
        "internal": (split == "train", split == "val", {"internal": split == "test"}),
        "external": (a_tr, a_va, {"same_hospital": (hosp == "A") & (split == "test"), "external": hosp == "B"}),
    }

    results = []
    for train_name, (tr, va, tests) in trainings.items():
        norm = Normalizer().fit(inputs[tr])
        X = {"tr": norm.transform(inputs[tr]), "va": norm.transform(inputs[va])}
        X.update({t: norm.transform(inputs[m]) for t, m in tests.items()})
        masks = {"tr": tr, "va": va, **tests}
        sl = {k: patient_slices(pids[m]) for k, m in masks.items()}
        y = {k: y_all[m] for k, m in masks.items()}
        frame = {k: raw.loc[m, ["patient_id", LABEL]].reset_index(drop=True) for k, m in masks.items()}
        print(f"\n=== {train_name}: train {tr.sum():,} / val {va.sum():,} saat, {X['tr'].shape[1]} girdi ===", flush=True)

        scores = {}
        for name in ["gru", "transformer"]:
            start = time.time()
            model, epochs = train(name, X["tr"], y["tr"], sl["tr"], X["va"], y["va"], sl["va"])
            torch.save(model.state_dict(), MODELS_DIR / f"{name}_{train_name}.pt")
            scores[name] = {k: predict(model, X[k], sl[k]) for k in ["va", *tests]}
            minutes = (time.time() - start) / 60
            print(f"  {name}: {epochs} epoch, {minutes:.1f} dk", flush=True)

        lgbm = lgbm_scores(train_name, {k: masks[k] for k in ["va", *tests]})
        scores["lgbm"] = lgbm
        scores["lgbm+gru"] = {k: (logit(lgbm[k]) + logit(scores["gru"][k])) / 2 for k in lgbm}

        for name, s in scores.items():
            val_df = frame["va"].assign(score=s["va"])
            th, val_u = best_threshold(val_df, "score")
            for test_name in tests:
                m = evaluate(frame[test_name].assign(score=s[test_name]), "score", th)
                results.append({"setup": test_name, "model": name, "threshold": th, "val_utility": val_u, **m})
                print(f"  {test_name:14s} {name:12s} utility={m['utility']:.3f} auroc={m['auroc']:.3f} "
                      f"auprc={m['auprc']:.3f}", flush=True)

    (RESULTS_DIR / "05_metrics.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    print(f"\nSonuçlar: {RESULTS_DIR / '05_metrics.json'}")


if __name__ == "__main__":
    main()
