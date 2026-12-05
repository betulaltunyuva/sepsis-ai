"""Patient sequences for the deep learning models.

LightGBM is given 194 hand-crafted features. The sequence models are given only the "raw"
information for each hour, and are expected to learn the trends themselves:

  value   (34)  last measured value (carried forward)
  mask    (34)  was it measured in this hour? (0/1)
  delta   (34)  hours since the last measurement, log(1+x)
  static  (7)   age, gender, unit fields, time since hospital admission, hours in the ICU

Missing data is represented with mask + delta, similar to the idea of GRU-D (Che et al., 2018).
"""

import numpy as np
import pandas as pd
import torch

from sepsisai.config import LABS, VITALS

SEQ_VARS = VITALS + LABS


def build_inputs(data: pd.DataFrame) -> pd.DataFrame:
    """data: the raw hourly table (patient_id, hour, ...), in hour order within each patient."""
    pid = data["patient_id"]
    hour = data["hour"].astype("float32")
    raw = data[SEQ_VARS].astype("float32")
    measured = raw.notna()

    values = raw.groupby(pid, sort=False).ffill()
    last = measured.mul(hour, axis=0).where(measured).groupby(pid, sort=False).ffill()
    since = np.log1p(last.rsub(hour, axis=0))

    static = pd.DataFrame({
        "Age": data["Age"],
        "Gender": data["Gender"],
        "Unit1": data["Unit1"].fillna(0),
        "Unit2": data["Unit2"].fillna(0),
        "unit_known": data["Unit1"].notna().astype("float32"),
        "HospAdmTime": data["HospAdmTime"],
        "ICULOS": np.log1p(data["ICULOS"]),
    })
    return pd.concat([
        values.add_suffix("_val"),
        measured.astype("float32").add_suffix("_mask"),
        since.add_suffix("_since"),
        static,
    ], axis=1).astype("float32")


class Normalizer:
    """Learns mean/std on the train set; standardizes everything except the masks, and sets missing values to 0 (the mean)."""

    def fit(self, X: pd.DataFrame) -> "Normalizer":
        self.cols = [c for c in X.columns if not c.endswith("_mask")]
        self.mean = X[self.cols].mean()
        self.std = X[self.cols].std().replace(0, 1).fillna(1)
        self.mean = self.mean.fillna(0)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = X.copy()
        X[self.cols] = ((X[self.cols] - self.mean) / self.std).clip(-5, 5)
        return X.fillna(0).to_numpy(dtype=np.float32)


def patient_slices(patient_ids: np.ndarray) -> list[slice]:
    """Turns consecutive row blocks (one per patient) into a list of slices."""
    starts = np.flatnonzero(np.r_[True, patient_ids[1:] != patient_ids[:-1]])
    ends = np.r_[starts[1:], len(patient_ids)]
    return [slice(s, e) for s, e in zip(starts, ends)]


def make_batches(slices: list[slice], batch_size: int, shuffle: bool, rng=None) -> list[list[slice]]:
    """Puts patients of similar length in the same batch (less padding = faster)."""
    order = np.argsort([s.stop - s.start for s in slices], kind="stable")
    batches = [[slices[i] for i in order[k: k + batch_size]] for k in range(0, len(order), batch_size)]
    if shuffle:
        rng.shuffle(batches)
    return batches


def collate(X: np.ndarray, y: np.ndarray | None, batch: list[slice]):
    """Pads patients on the right with zeros into a (B, T, D) tensor. Because the models are causal,
    padding at the end does not affect the output of the real hours."""
    T = max(s.stop - s.start for s in batch)
    xb = np.zeros((len(batch), T, X.shape[1]), dtype=np.float32)
    mb = np.zeros((len(batch), T), dtype=bool)
    yb = np.zeros((len(batch), T), dtype=np.float32)
    for i, s in enumerate(batch):
        n = s.stop - s.start
        xb[i, :n] = X[s]
        mb[i, :n] = True
        if y is not None:
            yb[i, :n] = y[s]
    return torch.from_numpy(xb), torch.from_numpy(yb), torch.from_numpy(mb)
