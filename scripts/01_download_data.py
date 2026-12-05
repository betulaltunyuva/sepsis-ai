"""Downloads the PhysioNet 2019 Sepsis Challenge data.

Every patient is a separate .psv file on PhysioNet (~40,000 files). The files are first downloaded one by one into
a cache folder outside the project (see CACHE_DIR); if the script is interrupted, running it again downloads only
the missing files. When all are done, one zip archive per hospital is written under data/raw/.

Run:  python scripts/01_download_data.py
"""

import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

from sepsisai.config import CACHE_DIR, HOSPITALS, PHYSIONET_URL, RAW_DIR

MAX_WORKERS = 16     # moderate parallelism, to go easy on the server
TIMEOUT = (10, 60)   # (connect, read) seconds; a stuck request should not wait long
MAX_PASSES = 5       # retry passes for failed files

session = requests.Session()
session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=MAX_WORKERS))


def list_patient_files(folder: str) -> list[str]:
    # The listing page is large and the connection sometimes drops: retry, and save it to disk once fetched
    saved = CACHE_DIR / f"{folder}_files.txt"
    if saved.exists():
        return saved.read_text().split()
    for attempt in range(1, MAX_PASSES + 1):
        try:
            html = session.get(f"{PHYSIONET_URL}/{folder}/", timeout=120).text
            break
        except requests.RequestException as e:
            print(f"Could not get the file list (attempt {attempt}): {e}")
            time.sleep(5 * attempt)
    else:
        raise SystemExit("Could not get the file list; run the script again.")
    files = sorted(set(re.findall(r'href="(p\d+\.psv)"', html)))
    saved.parent.mkdir(parents=True, exist_ok=True)
    saved.write_text("\n".join(files))
    return files


def fetch(folder: str, name: str, dest: Path) -> None:
    response = session.get(f"{PHYSIONET_URL}/{folder}/{name}", timeout=TIMEOUT)
    response.raise_for_status()
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(response.content)
    tmp.replace(dest)  # a half-written file must not look complete


def download_hospital(hospital: str, folder: str) -> None:
    target = RAW_DIR / f"{folder}.zip"
    if target.exists():
        print(f"[{hospital}] {target.name} already exists, skipping.")
        return

    files = list_patient_files(folder)
    cache = CACHE_DIR / folder
    cache.mkdir(parents=True, exist_ok=True)
    print(f"[{hospital}] {len(files)} patient files found.")

    for attempt in range(1, MAX_PASSES + 1):
        missing = [n for n in files if not (cache / n).exists()]
        if not missing:
            break
        print(f"[{hospital}] Pass {attempt}: {len(missing)} files to download.")
        failed = 0
        with ThreadPoolExecutor(MAX_WORKERS) as pool:
            futures = [pool.submit(fetch, folder, n, cache / n) for n in missing]
            for future in tqdm(as_completed(futures), total=len(futures), desc=f"Hospital {hospital}"):
                if future.exception() is not None:
                    failed += 1
        if failed:
            print(f"[{hospital}] {failed} files failed, will retry.")
    else:
        missing = [n for n in files if not (cache / n).exists()]
        if missing:
            raise SystemExit(f"[{hospital}] {len(missing)} files could not be downloaded; run the script again.")

    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in files:
            zf.write(cache / name, arcname=name)
    print(f"[{hospital}] Saved: {target}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for hospital, folder in HOSPITALS.items():
        download_hospital(hospital, folder)


if __name__ == "__main__":
    main()
