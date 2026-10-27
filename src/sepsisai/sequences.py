"""Derin öğrenme modelleri için hasta dizileri.

LightGBM'e elle hazırlanmış 194 özellik veriyorduk. Dizi modellerine ise her saat için
"ham" bilgiyi veriyoruz ve trendleri modelin kendisinin öğrenmesini bekliyoruz:

  değer   (34)  son ölçülen değer (ileri taşınmış)
  maske   (34)  bu saatte ölçüldü mü? (0/1)
  süre    (34)  son ölçümden bu yana geçen saat, log(1+x)
  sabit   (7)   yaş, cinsiyet, ünite bilgisi, hastaneye yatıştan geçen süre, yoğun bakım saati

Eksik veri GRU-D (Che ve ark., 2018) fikrine benzer şekilde maske + süre ile temsil edilir.
"""

import numpy as np
import pandas as pd
import torch

from sepsisai.config import LABS, VITALS

SEQ_VARS = VITALS + LABS


def build_inputs(data: pd.DataFrame) -> pd.DataFrame:
    """data: ham saatlik tablo (patient_id, hour, ...), hasta içinde saat sırasında."""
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
    """Train setinde ortalama/std öğrenir; maskeler hariç standartlaştırır, boşları 0 (ortalama) yapar."""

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
    """Ardışık satır bloklarını (her biri bir hasta) slice listesine çevirir."""
    starts = np.flatnonzero(np.r_[True, patient_ids[1:] != patient_ids[:-1]])
    ends = np.r_[starts[1:], len(patient_ids)]
    return [slice(s, e) for s, e in zip(starts, ends)]


def make_batches(slices: list[slice], batch_size: int, shuffle: bool, rng=None) -> list[list[slice]]:
    """Benzer uzunluktaki hastaları aynı batch'e koyar (daha az boş doldurma = daha hızlı)."""
    order = np.argsort([s.stop - s.start for s in slices], kind="stable")
    batches = [[slices[i] for i in order[k: k + batch_size]] for k in range(0, len(order), batch_size)]
    if shuffle:
        rng.shuffle(batches)
    return batches


def collate(X: np.ndarray, y: np.ndarray | None, batch: list[slice]):
    """Hastaları sağdan sıfırla doldurup (B, T, D) tensöre çevirir. Modeller nedensel olduğu için
    sondaki dolgu, gerçek saatlerin çıktısını etkilemez."""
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
