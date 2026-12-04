"""Kalibrasyon: modelin verdiği risk, gerçekte görülen orana ne kadar uyuyor?

Ayırt etme gücü (AUROC) hastaları doğru sıraya koymayı ölçer; kalibrasyon ise sayının kendisinin doğru olup
olmadığını: model "%10 risk" dediği saatlerin gerçekten ~%10'unda sepsis etiketi var mı?

Bu modülün ölçüleri (hepsi saat bazında; isteğe bağlı ağırlıkla, böylece hasta bazlı bootstrap'te
yeniden çekilen hastalar ağırlık olarak verilebilir):
  E/O         beklenen / gözlenen: ortalama tahmin ÷ gerçek oran. 1 = ortalamada doğru, >1 = riski abartıyor
  citl        "calibration-in-the-large": eğim 1'e sabitken log-odds kayması. 0 = doğru, <0 = abartıyor
  slope       kalibrasyon eğimi: y ~ a + b·logit(p) lojistik uydurmasında b. 1 = doğru,
              <1 = tahminler fazla uç (yüksekler fazla yüksek, düşükler fazla düşük), >1 = fazla temkinli
  brier       ortalama (p - y)²
  ece         beklenen kalibrasyon hatası: eşit sayıda saat içeren dilimlerde |ortalama tahmin - gözlenen oran|

Yeniden kalibrasyon: Platt (logit üzerinde 2 parametreli lojistik) ve izotonik regresyon. İkisi de skorların
sırasını değiştirmez (izotonik yalnızca eşitlik yaratabilir); yani AUROC aynı kalır, değişen sadece sayının
anlamıdır.
"""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

EPS = 1e-9


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(x) -> np.ndarray:
    # tanh biçimi taşmaz ve bu makinede scipy.special.expit'ten ~3 kat hızlı
    return 0.5 * (1 + np.tanh(0.5 * np.asarray(x, dtype=float)))


def newton_steps(x, y, w, a: float, b: float, slope: bool = True, steps: int = 2) -> tuple[float, float]:
    """Verilen noktadan birkaç saf Newton adımı (adım yarılama yok).

    Bootstrap için: her çekiliş tüm veriyle bulunan çözümün çok yakınındadır; oradan iki Newton adımı
    tam çözümle ~1e-5 içinde aynı sonucu verir (güven aralıklarının genişliği ~1e-2), ama çok daha hızlıdır.
    """
    for _ in range(steps):
        p = sigmoid(a + b * x)
        r, h = w * (y - p), w * p * (1 - p) + 1e-12
        if slope:
            hx = h * x
            hess = np.array([[h.sum(), hx.sum()], [hx.sum(), (hx * x).sum()]])
            da, db = np.linalg.lstsq(hess, np.array([r.sum(), (r * x).sum()]), rcond=None)[0]
            a, b = a + da, b + db
        else:
            a += r.sum() / h.sum()
    return float(a), float(b)


def logistic_fit(x, y, weight=None, slope: bool = True, iters: int = 50, tol: float = 1e-7,
                 start: tuple[float, float] = (0.0, 1.0)) -> tuple[float, float]:
    """Ağırlıklı lojistik regresyon, Newton yöntemiyle.

    slope=True:  y ~ a + b·x          döndürür (a, b)
    slope=False: y ~ a + x  (offset)  döndürür (a, 1.0)
    Başlangıç (0, 1): tahminler iyi kalibre ise birkaç adımda yakınsar. Bootstrap'te nokta tahmininden
    başlatmak (start) adım sayısını iyice azaltır.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    w = np.ones_like(x) if weight is None else np.asarray(weight, dtype=float)

    def loglik(a, b):
        z = a + b * x
        return float((w * (y * z - np.logaddexp(0, z))).sum())

    a, b = (float(start[0]), 1.0) if not slope else (float(start[0]), float(start[1]))
    current = loglik(a, b)
    for _ in range(iters):
        p = sigmoid(a + b * x)
        r, h = w * (y - p), w * p * (1 - p) + 1e-12
        if slope:
            grad = np.array([r.sum(), (r * x).sum()])
            hess = np.array([[h.sum(), (h * x).sum()], [(h * x).sum(), (h * x * x).sum()]])
            step = np.linalg.lstsq(hess, grad, rcond=None)[0]
        else:
            step = np.array([r.sum() / h.sum(), 0.0])
        if np.abs(step).max() < tol:  # yakınsadı; yuvarlama gürültüsüyle uğraşma
            a, b = a + step[0], b + step[1]
            break
        # Adım yarılama: olabilirlik artmıyorsa adımı küçült (uç tahminlerde Newton taşabilir)
        for _ in range(30):
            new = loglik(a + step[0], b + step[1])
            if new >= current - 1e-10 * abs(current):
                break
            step = step / 2
        a, b, current = a + step[0], b + step[1], new
        if np.abs(step).max() < tol:
            break
    return float(a), float(b)


def ece(y, p, weight=None, n_bins: int = 20) -> float:
    """Eşit sayıda saat içeren (tahmin sırasına göre) dilimlerle beklenen kalibrasyon hatası."""
    curve = reliability_curve(y, p, weight=weight, n_bins=n_bins)
    return float((curve["weight"] * (curve["mean_pred"] - curve["observed"]).abs()).sum() / curve["weight"].sum())


def reliability_curve(y, p, weight=None, n_bins: int = 20) -> pd.DataFrame:
    """Tahmin sırasına göre n_bins dilim: her dilimde ortalama tahmin, gözlenen oran ve toplam ağırlık."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    w = np.ones_like(p) if weight is None else np.asarray(weight, dtype=float)
    order = np.argsort(p, kind="stable")
    cum = np.cumsum(w[order])
    # Dilim, saatin ağırlıklı sıradaki konumuna göre; sonra saatlerin özgün sırasına geri döner
    bins = _unsort(np.minimum(((cum - w[order] / 2) / cum[-1] * n_bins).astype(int), n_bins - 1), order)
    df = pd.DataFrame({"bin": bins, "w": w, "wp": w * p, "wy": w * y})
    g = df.groupby("bin").sum()
    g = g[g["w"] > 0]
    return pd.DataFrame({"mean_pred": g["wp"] / g["w"], "observed": g["wy"] / g["w"], "weight": g["w"]}).reset_index()


def _unsort(values_in_sorted_order: np.ndarray, order: np.ndarray) -> np.ndarray:
    out = np.empty_like(values_in_sorted_order)
    out[order] = values_in_sorted_order
    return out


def calibration_stats(y, p, weight=None, n_bins: int = 20) -> dict:
    """Tek bir tahmin kümesi için tüm kalibrasyon ölçüleri (bkz. modül açıklaması)."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    w = np.ones_like(p) if weight is None else np.asarray(weight, dtype=float)
    observed = float((w * y).sum() / w.sum())
    expected = float((w * p).sum() / w.sum())
    lp = logit(p)
    citl, _ = logistic_fit(lp, y, w, slope=False)
    intercept, slope = logistic_fit(lp, y, w, slope=True)
    return {
        "observed": observed,
        "expected": expected,
        "e_o": expected / observed,
        "citl": citl,
        "intercept": intercept,
        "slope": slope,
        "brier": float((w * (p - y) ** 2).sum() / w.sum()),
        "ece": ece(y, p, w, n_bins),
    }


def bootstrap_calibration(y, p, patient_codes, n_boot: int = 200, seed: int = 42,
                          keys=("e_o", "citl", "slope")) -> pd.DataFrame:
    """Hasta bazlı bootstrap: hastalar iadeli çekilir, çekilme sayısı o hastanın saatlerine ağırlık olur.

    Döndürür: her satır bir çekiliş, sütunlar istenen ölçüler. (ECE ve Brier hesaplanmaz; yavaş ve gereksiz.)
    """
    y, lp = np.asarray(y, dtype=float), logit(p)
    p = np.asarray(p, dtype=float)
    codes = np.asarray(patient_codes)
    n = codes.max() + 1
    citl0 = logistic_fit(lp, y, slope=False) if "citl" in keys else None
    slope0 = logistic_fit(lp, y, slope=True) if "slope" in keys else None
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n)[codes].astype(float)
        row = {}
        if "e_o" in keys:
            row["e_o"] = (w * p).sum() / (w * y).sum()
        if "citl" in keys:
            row["citl"] = newton_steps(lp, y, w, *citl0, slope=False)[0]
        if "slope" in keys:
            row["slope"] = newton_steps(lp, y, w, *slope0, slope=True)[1]
        rows.append(row)
    return pd.DataFrame(rows)


class PlattCalibrator:
    """p' = sigmoid(a + b·logit(p)). İki parametre: az veriyle bile kararlı."""

    def fit(self, p, y, weight=None) -> "PlattCalibrator":
        self.a, self.b = logistic_fit(logit(p), y, weight, slope=True)
        return self

    def transform(self, p) -> np.ndarray:
        return sigmoid(self.a + self.b * logit(p))


class IsotonicCalibrator:
    """Monoton, parça parça sabit eşleme. Esnek ama az veride basamaklı ve oynak olabilir."""

    def fit(self, p, y, weight=None) -> "IsotonicCalibrator":
        self.model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.model.fit(np.asarray(p, dtype=float), np.asarray(y, dtype=float), sample_weight=weight)
        return self

    def transform(self, p) -> np.ndarray:
        return self.model.predict(np.asarray(p, dtype=float))


CALIBRATORS = {"platt": PlattCalibrator, "isotonic": IsotonicCalibrator}
