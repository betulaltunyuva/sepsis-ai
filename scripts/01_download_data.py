"""PhysioNet 2019 Sepsis Challenge verisini indirir.

Her hasta PhysioNet'te ayrı bir .psv dosyası (~40.000 dosya). Dosyalar önce
OneDrive dışındaki bir önbellek klasörüne tek tek indirilir; script yarıda
kesilirse tekrar çalıştırıldığında sadece eksik dosyaları indirir. Hepsi
tamamlanınca her hastane için data/raw/ altına tek bir zip arşivi yazılır.

Çalıştırma:  python scripts/01_download_data.py
"""

import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

from sepsisai.config import CACHE_DIR, HOSPITALS, PHYSIONET_URL, RAW_DIR

MAX_WORKERS = 16     # sunucuyu yormamak için ölçülü paralellik
TIMEOUT = (10, 60)   # (bağlanma, okuma) saniye; takılan istek uzun süre beklemesin
MAX_PASSES = 5       # başarısız dosyalar için tekrar deneme turu

session = requests.Session()
session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=MAX_WORKERS))


def list_patient_files(folder: str) -> list[str]:
    # Liste sayfası büyük ve bağlantı bazen yarıda kopuyor: tekrar dene, bir kez alınca diske kaydet
    saved = CACHE_DIR / f"{folder}_files.txt"
    if saved.exists():
        return saved.read_text().split()
    for attempt in range(1, MAX_PASSES + 1):
        try:
            html = session.get(f"{PHYSIONET_URL}/{folder}/", timeout=120).text
            break
        except requests.RequestException as e:
            print(f"Dosya listesi alınamadı (deneme {attempt}): {e}")
            time.sleep(5 * attempt)
    else:
        raise SystemExit("Dosya listesi alınamadı; script'i tekrar çalıştırın.")
    files = sorted(set(re.findall(r'href="(p\d+\.psv)"', html)))
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text("\n".join(files))
    return files


def fetch(folder: str, name: str, dest: Path) -> None:
    response = session.get(f"{PHYSIONET_URL}/{folder}/{name}", timeout=TIMEOUT)
    response.raise_for_status()
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(response.content)
    tmp.replace(dest)  # yarım yazılmış dosya tamamlanmış sanılmasın


def download_hospital(hospital: str, folder: str) -> None:
    target = RAW_DIR / f"{folder}.zip"
    if target.exists():
        print(f"[{hospital}] {target.name} zaten var, atlanıyor.")
        return

    files = list_patient_files(folder)
    cache = CACHE_DIR / folder
    cache.mkdir(parents=True, exist_ok=True)
    print(f"[{hospital}] {len(files)} hasta dosyası bulundu.")

    for attempt in range(1, MAX_PASSES + 1):
        missing = [n for n in files if not (cache / n).exists()]
        if not missing:
            break
        print(f"[{hospital}] Tur {attempt}: {len(missing)} dosya indirilecek.")
        failed = 0
        with ThreadPoolExecutor(MAX_WORKERS) as pool:
            futures = [pool.submit(fetch, folder, n, cache / n) for n in missing]
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"Hastane {hospital}"):
                if future.exception() is not None:
                    failed += 1
        if failed:
            print(f"[{hospital}] {failed} dosya başarısız, tekrar denenecek.")
    else:
        missing = [n for n in files if not (cache / n).exists()]
        if missing:
            raise SystemExit(f"[{hospital}] {len(missing)} dosya indirilemedi; script'i tekrar çalıştırın.")

    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in files:
            zf.write(cache / name, arcname=name)
    print(f"[{hospital}] Kaydedildi: {target}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for hospital, folder in HOSPITALS.items():
        download_hospital(hospital, folder)


if __name__ == "__main__":
    main()
