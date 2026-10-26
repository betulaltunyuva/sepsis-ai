"""Hasta bazlı veri bölmelerini oluşturur.

Neden hasta bazlı?
  Aynı hastanın bazı saatleri eğitimde, bazıları testte olursa model hastayı
  "ezberler" ve skor sahte şekilde yüksek çıkar. Bu yüzden bir hastanın
  tüm saatleri tek bir bölmede durur.

İki ayrı değerlendirme kurgusu:
  split     -> train / val / test (%70 / %15 / %15), iki hastane karışık,
               sepsis oranı ve hastane dengesi korunarak (stratified)
  external  -> A hastanesi = train, B hastanesi = external_test
               "Modeli başka bir hastaneye götürsek çalışır mı?" sorusu

Çıktı: splits/patient_splits.csv  (git'e girer, her deney aynı bölmeyi kullanır)

Çalıştırma:  python scripts/04_make_splits.py
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from sepsisai.config import DATASET_PARQUET, LABEL, SEED, SPLITS_CSV


def main() -> None:
    data = pd.read_parquet(DATASET_PARQUET, columns=["patient_id", "hospital", LABEL])
    patients = data.groupby("patient_id", observed=True).agg(
        hospital=("hospital", "first"), sepsis=(LABEL, "max")
    ).reset_index()
    strata = patients["hospital"].astype(str) + "_" + patients["sepsis"].astype(str)

    train, rest = train_test_split(patients, test_size=0.30, stratify=strata, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=strata.loc[rest.index], random_state=SEED)

    patients["split"] = "train"
    patients.loc[val.index, "split"] = "val"
    patients.loc[test.index, "split"] = "test"
    patients["external"] = patients["hospital"].map({"A": "train", "B": "external_test"})

    SPLITS_CSV.parent.mkdir(parents=True, exist_ok=True)
    patients[["patient_id", "hospital", "sepsis", "split", "external"]].to_csv(SPLITS_CSV, index=False)

    summary = patients.groupby("split").agg(
        hasta=("patient_id", "size"), sepsis_orani=("sepsis", "mean"),
        A_orani=("hospital", lambda h: (h == "A").mean()),
    )
    print(summary.round(3).to_string())
    print(f"\nKaydedildi: {SPLITS_CSV}")


if __name__ == "__main__":
    main()
