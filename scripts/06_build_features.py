"""Tüm hastalar için saatlik özellik tablosunu üretir.

Hastalar parça parça işlenir (özellikler hasta bazlı olduğu için sonuç aynıdır),
böylece bellek kullanımı düşük kalır.

Çıktı: data/processed/features.parquet
  patient_id, hospital, hour, SepsisLabel + ~180 özellik sütunu

Çalıştırma:  python scripts/06_build_features.py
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
    for start in tqdm(range(0, len(ids), PATIENTS_PER_CHUNK), desc="Özellikler"):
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
    print(f"{meta.num_rows:,} satır, {meta.num_columns - 4} özellik -> {FEATURES_PARQUET}")


if __name__ == "__main__":
    main()
