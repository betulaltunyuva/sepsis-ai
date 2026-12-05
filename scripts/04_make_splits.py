"""Creates the patient-level data splits.

Why patient-level?
  If some hours of a patient are in training and others in the test set, the model
  "memorizes" the patient and the score comes out falsely high. So all hours of a
  patient stay in a single split.

Two separate evaluation designs:
  split     -> train / val / test (70% / 15% / 15%), both hospitals mixed,
               stratified to keep the sepsis rate and the hospital balance
  external  -> hospital A = train, hospital B = external_test
               "Would the model work if we took it to another hospital?"

Output: splits/patient_splits.csv  (tracked in git, so every experiment uses the same split)

Run:  python scripts/04_make_splits.py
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
        patients=("patient_id", "size"), sepsis_rate=("sepsis", "mean"),
        share_A=("hospital", lambda h: (h == "A").mean()),
    )
    print(summary.round(3).to_string())
    print(f"\nSaved: {SPLITS_CSV}")


if __name__ == "__main__":
    main()
