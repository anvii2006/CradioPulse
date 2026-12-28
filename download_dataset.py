"""
download_dataset.py
Downloads and verifies the MIT-BIH Arrhythmia Database (v1.0.0) from PhysioNet.
Source: https://physionet.org/content/mitdb/1.0.0/
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import requests
import wfdb

BASE_URL = "https://physionet.org/files/mitdb/1.0.0"

# Standard 48 records in the MIT-BIH Arrhythmia Database
MITDB_RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107",
    "108", "109", "111", "112", "113", "114", "115", "116",
    "117", "118", "119", "121", "122", "123", "124", "200",
    "201", "202", "203", "205", "207", "208", "209", "210",
    "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
]

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset"


def is_record_complete(record_id: str, data_dir: Path = DATASET_DIR) -> bool:
    """Check whether .hea, .dat, and .atr files exist and are non-empty."""
    for ext in (".hea", ".dat", ".atr"):
        p = data_dir / f"{record_id}{ext}"
        if not p.exists() or p.stat().st_size == 0:
            return False
    return True


def _download_file(record_id: str, ext: str, data_dir: Path, timeout: int = 60) -> tuple[str, bool, str]:
    dest = data_dir / f"{record_id}{ext}"
    if dest.exists() and dest.stat().st_size > 0:
        return f"{record_id}{ext}", True, "cached"

    url = f"{BASE_URL}/{record_id}{ext}"
    try:
        resp = requests.get(url, stream=True, timeout=timeout)
        resp.raise_for_status()
        tmp_dest = dest.with_suffix(dest.suffix + ".part")
        with open(tmp_dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
        tmp_dest.replace(dest)
        return f"{record_id}{ext}", True, f"{dest.stat().st_size:,} bytes"
    except Exception as exc:
        return f"{record_id}{ext}", False, str(exc)


def download_mitdb(data_dir: Path = DATASET_DIR, records: list[str] | None = None, workers: int = 8) -> dict:
    """Download missing MIT-BIH Arrhythmia Database records directly from PhysioNet HTTPS."""
    data_dir.mkdir(parents=True, exist_ok=True)
    target_records = records or MITDB_RECORDS

    missing = [r for r in target_records if not is_record_complete(r, data_dir)]
    print(f"Target records: {len(target_records)} | Already complete: {len(target_records) - len(missing)} | Missing: {len(missing)}")

    if missing:
        tasks = [(rec, ext) for rec in missing for ext in (".hea", ".dat", ".atr")]
        print(f"Downloading {len(tasks)} files from {BASE_URL} with {workers} parallel threads...")
        done_count = 0
        dl_errors = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_download_file, rec, ext, data_dir) for rec, ext in tasks]
            for fut in as_completed(futures):
                fname, ok, msg = fut.result()
                done_count += 1
                if not ok:
                    dl_errors.append((fname, msg))
                    print(f"  [FAIL] {fname}: {msg}")
                elif done_count % 24 == 0 or done_count == len(tasks):
                    print(f"  Progress: {done_count}/{len(tasks)} files complete")
        if dl_errors:
            print(f"Warning: {len(dl_errors)} download errors occurred.")

    # Verify all records via wfdb reader
    verified, failed = [], []
    for rec in target_records:
        if is_record_complete(rec, data_dir):
            try:
                header = wfdb.rdheader(str(data_dir / rec))
                ann = wfdb.rdann(str(data_dir / rec), "atr")
                verified.append({
                    "record": rec,
                    "fs": int(header.fs),
                    "sig_len": int(header.sig_len),
                    "leads": list(header.sig_name),
                    "num_annotations": len(ann.sample),
                })
            except Exception as exc:
                print(f"Verification failed for record {rec}: {exc}")
                failed.append(rec)
        else:
            failed.append(rec)

    print(f"\nVerification summary: {len(verified)}/{len(target_records)} records verified.")
    if failed:
        print(f"Failed records: {failed}")
    else:
        total_samples = sum(v["sig_len"] for v in verified)
        total_anns = sum(v["num_annotations"] for v in verified)
        print(f"Total samples (per channel): {total_samples:,}")
        print(f"Total annotations: {total_anns:,}")
        print(f"Sampling frequencies found: {sorted({v['fs'] for v in verified})} Hz")

    return {"verified": verified, "failed": failed}


if __name__ == "__main__":
    download_mitdb()
