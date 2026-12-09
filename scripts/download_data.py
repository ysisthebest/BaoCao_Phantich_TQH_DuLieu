"""
Script tải tự động bộ dữ liệu gốc UCI Bike Sharing Dataset và ghi source_manifest.json.
Cách chạy: python scripts/download_data.py
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import urllib.request
import zipfile

UCI_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "bike_sharing.zip"

    if not zip_path.exists():
        print(f"Đang tải dữ liệu từ {UCI_URL} ...")
        urllib.request.urlretrieve(UCI_URL, zip_path)
        print(f"Đã tải xong: {zip_path} ({zip_path.stat().st_size:,} bytes)")
    else:
        print(f"Đã có sẵn tệp nén: {zip_path}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    print("Đã giải nén thành công: hour.csv, day.csv, Readme.txt")

    manifest = {
        "dataset_name": "Bike Sharing Dataset (UCI Machine Learning Repository)",
        "source_url": UCI_URL,
        "license": "CC BY 4.0 (Fanaee-T & Gama, 2013)",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": {
            name: {
                "size_bytes": (raw_dir / name).stat().st_size,
                "sha256": sha256_file(raw_dir / name),
            }
            for name in ["bike_sharing.zip", "hour.csv", "day.csv", "Readme.txt"]
            if (raw_dir / name).exists()
        },
    }
    manifest_path = raw_dir / "source_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu thông tin kiểm chứng nguồn dữ liệu tại: {manifest_path}")


if __name__ == "__main__":
    main()
