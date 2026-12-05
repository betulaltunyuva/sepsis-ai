"""How robust are the results? Seed variability + patient-level bootstrap confidence intervals.

1) Seed variability: the LightGBM (two variants) and the Transformer trained on A are trained with 3 different
   random seeds; how much the utility on A's test set and on hospital B moves is measured.
   (The seed-42 models are loaded from stages 4 and 5; the others are retrained.)
2) Bootstrap: 95% confidence intervals and paired model comparisons for the seed-42 models with 1,000
   patient-level draws. The confidence interval of the drop when the hospital changes (A test - B) is computed too.

Output: reports/results/08_robustness.json
Run:  python scripts/14_robustness.py   (~30-40 min on CPU; mostly Transformer training)
"""

import json
import time

import numpy as np
import pandas as pd
import torch

from sepsisai.config import DATASET_PARQUET, FEATURES_PARQUET, LABEL, MODELS_DIR, REPORTS_DIR, SEED, SPLITS_CSV
from sepsisai.deep import MODELS
from sepsisai.deep_training import predict, train
from sepsisai.metrics import UtilityScorer, best_threshold
from sepsisai.modeling import fit_lgbm, load_lgbm
from sepsisai.sequences import Normalizer, build_inputs, patient_slices
from sepsisai.stats import bootstrap_utility, compare, summarize

RESULTS_DIR = REPORTS_DIR / "results"
SEEDS = [SEED, 7, 123]
N_BOOT = 1000


class Setup:
    """One training setup: train/val rows and one or two test sets."""

    def __init__(self, name, tr, va, tests, raw, inputs, features):
        self.name, self.tr, self.va, self.tests = name, tr, va, tests
        self.masks = {"va": va, **tests}
        self.frames = {k: raw.loc[m, ["patient_id", LABEL]].reset_index(drop=True) for k, m in self.masks.items()}
        self.scorers = {k: UtilityScorer(self.frames[k]) for k in tests}
        self.y = {k: raw.loc[m, LABEL].to_numpy(dtype=np.float32) for k, m in {"tr": tr, **self.masks}.items()}
        pids = raw["patient_id"].to_numpy()
        self.slices = {k: patient_slices(pids[m]) for k, m in {"tr": tr, **self.masks}.items()}
        norm = Normalizer().fit(inputs[tr])
        self.X_seq = {k: norm.transform(inputs[m]) for k, m in {"tr": tr, **self.masks}.items()}
        self.features = features

    def lgbm_scores(self, booster) -> dict[str, np.ndarray]:
        cols = booster.feature_name()
        return {k: booster.predict(self.features.loc[m, cols]) for k, m in self.masks.items()}

    def fit_lgbm(self, cols, seed):
        f = self.features
        return fit_lgbm(f.loc[self.tr, cols], self.y["tr"], f.loc[self.va, cols], self.y["va"], seed=seed, log_every=0)

    def deep_scores(self, model) -> dict[str, np.ndarray]:
        return {k: predict(model, self.X_seq[k], self.slices[k]) for k in self.masks}

    def load_deep(self, name):
        model = MODELS[name](d_in=self.X_seq["tr"].shape[1])
        model.load_state_dict(torch.load(MODELS_DIR / f"{name}_{self.name}.pt"))
        return model

    def train_deep(self, name, seed):
        model, _ = train(name, self.X_seq["tr"], self.y["tr"], self.slices["tr"],
                         self.X_seq["va"], self.y["va"], self.slices["va"], seed=seed)
        return model

    def evaluate(self, scores) -> tuple[float, dict[str, float], dict[str, np.ndarray]]:
        """Threshold by utility on val; returns: threshold, test utilities, test alarm vectors."""
        th, _ = best_threshold(self.frames["va"].assign(s=scores["va"]), "s")
        preds = {k: scores[k] >= th for k in self.tests}
        return th, {k: self.scorers[k](p) for k, p in preds.items()}, preds


def main() -> None:
    raw = pd.read_parquet(DATASET_PARQUET)
    splits = pd.read_csv(SPLITS_CSV, index_col="patient_id")
    split = raw["patient_id"].map(splits["split"]).to_numpy()
    hosp = raw["hospital"].astype(str).to_numpy()
    inputs = build_inputs(raw)
    features = pd.read_parquet(FEATURES_PARQUET)
    lgbm_cols = load_lgbm("lgbm_internal").feature_name()
    no_time_cols = load_lgbm("lgbm_no_time_internal").feature_name()

    a_tr, a_va = (hosp == "A") & (split == "train"), (hosp == "A") & (split == "val")
    setups = {
        "internal": Setup("internal", split == "train", split == "val", {"internal": split == "test"},
                          raw, inputs, features),
        "external": Setup("external", a_tr, a_va,
                          {"same_hospital": (hosp == "A") & (split == "test"), "external": hosp == "B"},
                          raw, inputs, features),
    }
    del inputs

    seed_rows, preds42 = [], {}
    for sname, s in setups.items():
        seeds = SEEDS if sname == "external" else [SEED]
        for model in ["lgbm", "lgbm_no_time", "gru", "transformer"]:
            for seed in seeds if model != "gru" else [SEED]:
                start = time.time()
                if model.startswith("lgbm"):
                    cols = lgbm_cols if model == "lgbm" else no_time_cols
                    booster = load_lgbm(f"{model}_{sname}") if seed == SEED else s.fit_lgbm(cols, seed)
                    scores = s.lgbm_scores(booster)
                else:
                    net = s.load_deep(model) if seed == SEED else s.train_deep(model, seed)
                    scores = s.deep_scores(net)
                th, utils, preds = s.evaluate(scores)
                for test, u in utils.items():
                    seed_rows.append({"test": test, "model": model, "seed": seed, "threshold": th, "utility": u})
                    if seed == SEED:
                        preds42[(test, model)] = preds[test]
                print(f"{sname:9s} {model:13s} seed {seed:4d}: "
                      + "  ".join(f"{t}={u:.3f}" for t, u in utils.items())
                      + f"  ({(time.time() - start) / 60:.1f} min)", flush=True)

    # Bootstrap: the seed-42 models on every test set, paired
    intervals, comparisons, boots = [], [], {}
    pairs = [("lgbm", "lgbm_no_time"), ("lgbm", "transformer"), ("transformer", "lgbm"),
             ("transformer", "gru"), ("lgbm_no_time", "transformer")]
    for sname, s in setups.items():
        for test, scorer in s.scorers.items():
            p = {m: preds42[(test, m)] for m in ["lgbm", "lgbm_no_time", "gru", "transformer"]}
            boot = bootstrap_utility(scorer, p, n_boot=N_BOOT)
            boots[test] = boot
            summ = summarize(boot, {m: scorer(v) for m, v in p.items()})
            intervals += [{"test": test, "model": m, **row} for m, row in summ.to_dict("index").items()]
            comparisons += [{"test": test, "a": a, "b": b, **compare(boot, a, b)} for a, b in pairs]
            print(f"bootstrap {test} done", flush=True)

    # Drop when the hospital changes: A test and B are independent patient sets -> difference of independent draws
    drop = boots["same_hospital"] - boots["external"]
    drops = [{"model": m, "drop": float(drop[m].mean()), "lower_95": float(drop[m].quantile(0.025)),
              "upper_95": float(drop[m].quantile(0.975))} for m in drop]
    drop_compare = [{"a": a, "b": b, **{k: v for k, v in compare(drop, a, b).items()}}
                    for a, b in [("lgbm", "transformer"), ("gru", "transformer"), ("lgbm", "lgbm_no_time")]]

    out = {"seeds": seed_rows, "intervals": intervals, "comparisons": comparisons,
           "hospital_drop": drops, "hospital_drop_compare": drop_compare, "n_boot": N_BOOT}
    (RESULTS_DIR / "08_robustness.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"Results: {RESULTS_DIR / '08_robustness.json'}")


if __name__ == "__main__":
    main()
