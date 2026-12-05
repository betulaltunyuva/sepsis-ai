"""Builds the hourly feature table for all patients.

Patients are processed in chunks (the features are per patient, so the result is the same),
which keeps memory use low.

Output: data/processed/features.parquet
  patient_id, hospital, hour, SepsisLabel + 194 feature columns

Run:  python scripts/06_build_features.py
"""

import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
from tqdm import tqdm

from sepsisai.config import DATASET_PARQUET, FEATURES_PARQUET, LABEL
from sepsisai.features import build_features

PATIENTS_PER_CHUNK = 4000


def main() -> None:
    data = pd.read_parquet(DATASET_PARQUET)
    ids = data["patient_id"].unique()
    writer = None
    for start in tqdm(range(0, len(ids), PATIENTS_PER_CHUNK), desc="Features"):
        chunk = data[data["patient_id"].isin(ids[start: start + PATIENTS_PER_CHUNK])]
        feats = build_features(chunk)
        out = pd.concat([chunk[["patient_id", "hospital", "hour", LABEL]], feats], axis=1)
        out["hospital"] = out["hospital"].astype(str)
        table = pa.Table.from_pandas(out, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(FEATURES_PARQUET, table.schema)
        writer.write_table(table)
    writer.close()

    meta = pq.ParquetFile(FEATURES_PARQUET).metadata
    print(f"{meta.num_rows:,} rows, {meta.num_columns - 4} features -> {FEATURES_PARQUET}")


if __name__ == "__main__":
    main()
