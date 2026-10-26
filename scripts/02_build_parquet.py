"""İndirilen zip arşivlerindeki hasta dosyalarını tek bir Parquet tablosunda birleştirir.

Çıktı: data/processed/sepsis.parquet
Her satır = bir hastanın yoğun bakımdaki bir saati.
Eklenen sütunlar: patient_id, hospital (A/B), hour (yatıştan itibaren saat, 0'dan başlar)

Çalıştırma:  python scripts/02_build_parquet.py
"""

import zipfile

import pandas as pd
from tqdm import tqdm

from sepsisai.config import DATASET_PARQUET, HOSPITALS, LABEL, RAW_DIR


def read_hospital(hospital: str, folder: str) -> list[pd.DataFrame]:
    frames = []
    with zipfile.ZipFile(RAW_DIR / f"{folder}.zip") as zf:
        for name in tqdm(sorted(zf.namelist()), desc=f"Hastane {hospital}"):
            with zf.open(name) as f:
                df = pd.read_csv(f, sep="|")
            df.insert(0, "hour", range(len(df)))
            df.insert(0, "hospital", hospital)
            df.insert(0, "patient_id", name.removesuffix(".psv"))
            frames.append(df)
    return frames


def main() -> None:
    frames = []
    for hospital, folder in HOSPITALS.items():
        frames.extend(read_hospital(hospital, folder))

    data = pd.concat(frames, ignore_index=True)
    data["hospital"] = data["hospital"].astype("category")
    data[LABEL] = data[LABEL].astype("int8")

    DATASET_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(DATASET_PARQUET, index=False)
    print(f"{data['patient_id'].nunique()} hasta, {len(data):,} saat -> {DATASET_PARQUET}")


if __name__ == "__main__":
    main()
