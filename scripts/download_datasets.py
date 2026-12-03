import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("download_datasets")

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "configs" / "datasets.yaml"
MANIFEST_DIR = ROOT_DIR / "data" / "manifests"


def load_config(config_path: Path = CONFIG_PATH) -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> int:
    dest_dir = dest_dir.resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted_count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise zipfile.BadZipFile(f"Corrupt member in archive: {bad}")
        for member in zf.infolist():
            target_path = (dest_dir / member.filename).resolve()
            if not str(target_path).startswith(str(dest_dir)):
                raise ValueError(f"Unsafe ZIP path traversal detected: {member.filename}")
            if member.is_dir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(target_path, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted_count += 1
    return extracted_count


def download_http_with_resume(
    url: str,
    dest_path: Path,
    retries: int = 3,
    timeout: int = 30,
) -> dict[str, Any]:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    for attempt in range(1, retries + 1):
        try:
            existing_size = temp_path.stat().st_size if temp_path.exists() else 0
            headers = {"User-Agent": "CrowdFlux-Net/1.0"}
            if existing_size > 0:
                headers["Range"] = f"bytes={existing_size}-"

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                total_len = resp.headers.get("Content-Length")
                total_bytes = int(total_len) + (existing_size if status == 206 else 0) if total_len else None
                mode = "ab" if status == 206 else "wb"
                downloaded = existing_size if status == 206 else 0

                with open(temp_path, mode) as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)

                temp_path.replace(dest_path)
                return {
                    "status": "downloaded",
                    "bytes": downloaded,
                    "expected_bytes": total_bytes,
                    "sha256": compute_sha256(dest_path),
                }
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.warning("Attempt %d/%d failed for %s: %s", attempt, retries, url, exc)
            if attempt == retries:
                return {"status": "failed", "error": str(exc)}
            time.sleep(2 * attempt)

    return {"status": "failed", "error": "Exhausted retries"}


def check_kaggle_available() -> tuple[bool, str]:
    kaggle_exe = shutil.which("kaggle")
    if kaggle_exe is None:
        return False, "kaggle CLI not found in PATH"
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    access_token = Path.home() / ".kaggle" / "access_token"
    has_env = bool(
        (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
        or os.environ.get("KAGGLE_API_TOKEN")
    )
    if not kaggle_json.exists() and not access_token.exists() and not has_env:
        return False, "Kaggle credentials not configured (~/.kaggle/kaggle.json, ~/.kaggle/access_token, or env vars missing)"
    return True, "ok"


def download_kaggle_dataset(slug: str, dest_dir: Path) -> dict[str, Any]:
    ok, reason = check_kaggle_available()
    if not ok:
        return {"status": "blocked", "error": reason}
    dest_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["kaggle", "datasets", "download", "-d", slug, "-p", str(dest_dir), "--unzip"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            return {"status": "failed", "error": proc.stderr.strip() or proc.stdout.strip()}
        return {"status": "downloaded", "files": sum(1 for _ in dest_dir.rglob("*") if _.is_file())}
    except Exception as exc:
        return {"status": "failed", "error": str(exc)}


def count_files(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(1 for p in directory.rglob("*") if p.is_file())


def process_dataset(key: str, cfg: dict[str, Any]) -> dict[str, Any]:
    raw_dir = ROOT_DIR / cfg["raw_dir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    existing_files = count_files(raw_dir)
    if existing_files > 0:
        logger.info("[%s] Already has %d files in %s (skipping download).", key, existing_files, raw_dir)
        return {
            "dataset": key,
            "status": "present",
            "file_count": existing_files,
            "raw_dir": str(raw_dir),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    source_type = cfg["source_type"]
    if source_type == "http":
        url = cfg["url"]
        archive_name = url.split("/")[-1] or f"{key}.zip"
        archive_path = raw_dir / archive_name
        logger.info("[%s] Downloading from %s ...", key, url)
        res = download_http_with_resume(url, archive_path)
        if res["status"] == "downloaded" and archive_path.suffix.lower() == ".zip":
            try:
                extracted = safe_extract_zip(archive_path, raw_dir)
                res["extracted_files"] = extracted
                res["status"] = "extracted"
            except Exception as exc:
                res["status"] = "extract_failed"
                res["error"] = str(exc)
        res["dataset"] = key
        res["timestamp"] = datetime.now(timezone.utc).isoformat()
        return res

    if source_type == "kaggle":
        res = download_kaggle_dataset(cfg["kaggle_slug"], raw_dir)
        res["dataset"] = key
        res["timestamp"] = datetime.now(timezone.utc).isoformat()
        return res

    return {"dataset": key, "status": "failed", "error": f"Unknown source_type: {source_type}"}


def print_status(config: dict[str, Any]) -> None:
    print(f"{'Key':<14} {'Name':<20} {'Group':<8} {'Priority':<9} {'Source':<8} {'Files':<8}")
    print("-" * 72)
    for key, cfg in config["datasets"].items():
        raw_dir = ROOT_DIR / cfg["raw_dir"]
        n_files = count_files(raw_dir)
        print(
            f"{key:<14} {cfg['name']:<20} {cfg['group']:<8} "
            f"{str(cfg['priority']):<9} {cfg['source_type']:<8} {n_files:<8}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="CrowdFlux-Net Dataset Download Manager")
    parser.add_argument("--dataset", type=str, help="Single dataset key to download")
    parser.add_argument("--group", type=str, choices=["spatial", "video", "priority"], help="Dataset group")
    parser.add_argument("--verify", action="store_true", help="Verify downloaded dataset directories")
    parser.add_argument("--status", action="store_true", help="Show dataset availability status")
    args = parser.parse_args()

    config = load_config()
    datasets_cfg = config["datasets"]

    if args.status or args.verify:
        print_status(config)
        return

    targets: list[str] = []
    if args.dataset:
        if args.dataset not in datasets_cfg:
            raise SystemExit(f"Unknown dataset '{args.dataset}'. Available: {list(datasets_cfg.keys())}")
        targets = [args.dataset]
    elif args.group:
        if args.group == "priority":
            targets = [k for k, v in datasets_cfg.items() if v.get("priority")]
        else:
            targets = [k for k, v in datasets_cfg.items() if v.get("group") == args.group]
    else:
        parser.print_help()
        return

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for key in targets:
        res = process_dataset(key, datasets_cfg[key])
        results.append(res)
        logger.info("[%s] Result: %s", key, res)

    out_path = MANIFEST_DIR / "download_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved download report to %s", out_path)


if __name__ == "__main__":
    main()
