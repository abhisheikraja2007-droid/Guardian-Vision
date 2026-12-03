import argparse
import importlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROTECTED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "configs",
    "datasets",
    "models",
    "physics",
    "trainers",
    "eval",
    "scripts",
    "tests",
    "docs",
    "data",
    "_legacy_archive",
}

PROTECTED_FILES = {
    ".gitignore",
    "requirements.txt",
    "pytest.ini",
    "README.md",
}

LEGACY_CANDIDATES = [
    ("dist", "directory", "Vite/React production build output from legacy Guardian Vision frontend"),
    ("node_modules", "directory", "Node.js dependencies for legacy Guardian Vision frontend"),
    ("public", "directory", "Static assets for legacy Guardian Vision React frontend"),
    ("server", "directory", "Legacy Node.js/Express backend server for Guardian Vision"),
    ("src", "directory", "Legacy React/Vite frontend source code for Guardian Vision"),
    (".env", "file", "Legacy environment file for Guardian Vision"),
    ("custom_tracker.yaml", "file", "Legacy ByteTrack/YOLO tracker configuration"),
    ("detector.env", "file", "Legacy Guardian Vision YOLO detector environment config"),
    ("detector.py", "file", "Legacy Guardian Vision YOLO + ByteTrack + MQTT detector script"),
    ("eslint.config.js", "file", "Legacy ESLint config for React frontend"),
    ("file.log", "file", "Legacy empty log file"),
    ("index.html", "file", "Legacy Vite/React entry HTML"),
    ("package.json", "file", "Legacy Node.js package manifest for Guardian Vision"),
    ("package-lock.json", "file", "Legacy Node.js lockfile for Guardian Vision"),
    ("postcss.config.js", "file", "Legacy PostCSS config for Tailwind CSS"),
    ("tailwind.config.js", "file", "Legacy Tailwind CSS config for Guardian Vision UI"),
    ("vite.config.js", "file", "Legacy Vite bundler config for Guardian Vision UI"),
    ("yolo11n.pt", "file", "Legacy YOLO11n weights used by detector.py"),
]


def is_protected(rel_path: Path) -> bool:
    parts = rel_path.parts
    if not parts:
        return True
    if parts[0] in PROTECTED_DIRS:
        return True
    if str(rel_path) in PROTECTED_FILES or parts[0] in PROTECTED_FILES:
        return True
    return False


def discover_legacy_items() -> list[dict]:
    items = []
    for rel_str, kind, reason in LEGACY_CANDIDATES:
        p = PROJECT_ROOT / rel_str
        if not p.exists():
            continue
        if is_protected(Path(rel_str)):
            continue
        items.append({
            "path": rel_str,
            "kind": kind,
            "reason": reason,
            "exists": True,
        })
    return items


def run_verify() -> dict:
    checks = {"protected_dirs": {}, "protected_files": {}, "imports": {}, "ok": True}
    for d in ["configs", "datasets", "physics", "scripts", "tests", "docs", "data"]:
        exists = (PROJECT_ROOT / d).is_dir()
        checks["protected_dirs"][d] = exists
        if not exists:
            checks["ok"] = False
    for f in [".gitignore", "requirements.txt", "pytest.ini"]:
        exists = (PROJECT_ROOT / f).is_file()
        checks["protected_files"][f] = exists
        if not exists:
            checks["ok"] = False
    for mod in ["datasets.parsers", "datasets.spatial_loader", "datasets.video_loader", "physics.social_force"]:
        try:
            importlib.import_module(mod)
            checks["imports"][mod] = "ok"
        except Exception as e:
            checks["imports"][mod] = f"error: {e}"
            checks["ok"] = False
    return checks


def write_report(items: list[dict], mode: str, verify_res: dict | None = None) -> None:
    report_path = PROJECT_ROOT / "docs" / "LEGACY_CLEANUP_REPORT.md"
    lines = [
        "# Legacy Guardian Vision Cleanup Report",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).isoformat()}",
        f"- **Project Root:** `{PROJECT_ROOT}`",
        f"- **Mode:** `{mode}`",
        "",
        "## Identified Legacy Artifacts",
        "",
        "| Path | Type | Reason | Archived | Deleted |",
        "| :--- | :--- | :--- | :---: | :---: |",
    ]
    for it in items:
        archived = "Yes" if it.get("archived") else "No"
        deleted = "Yes" if it.get("deleted") else "No"
        lines.append(f"| `{it['path']}` | {it['kind']} | {it['reason']} | {archived} | {deleted} |")

    if verify_res is not None:
        lines.extend([
            "",
            "## Verification Results",
            "",
            f"- **Overall Status:** {'PASS' if verify_res['ok'] else 'FAIL'}",
            f"- **Protected Dirs:** `{json.dumps(verify_res['protected_dirs'])}`",
            f"- **Protected Files:** `{json.dumps(verify_res['protected_files'])}`",
            f"- **Imports:** `{json.dumps(verify_res['imports'])}`",
        ])

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Safe Legacy Guardian Vision Cleanup")
    parser.add_argument("--execute", action="store_true", help="Archive verified legacy items to _legacy_archive/")
    parser.add_argument("--verify", action="store_true", help="Verify protected resources and imports")
    parser.add_argument("--delete-permanently", action="store_true", help="Permanently delete archived items")
    parser.add_argument("--confirm-permanent-delete", action="store_true", help="Explicit confirmation for permanent deletion")
    args = parser.parse_args()

    if args.verify:
        res = run_verify()
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1

    items = discover_legacy_items()
    if not args.execute:
        print(f"[DRY RUN] Found {len(items)} legacy items in {PROJECT_ROOT}:")
        for it in items:
            print(f"  - {it['path']} ({it['kind']}): {it['reason']}")
        write_report(items, "dry-run")
        return 0

    if args.delete_permanently:
        if not args.confirm_permanent_delete:
            print("ERROR: --delete-permanently requires --confirm-permanent-delete", file=sys.stderr)
            return 1
        archive_dir = PROJECT_ROOT / "_legacy_archive"
        if archive_dir.exists():
            shutil.rmtree(archive_dir)
            print(f"Permanently deleted {archive_dir}")
        for it in items:
            it["deleted"] = True
        write_report(items, "delete-permanently")
        return 0

    archive_dir = PROJECT_ROOT / "_legacy_archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    for it in items:
        src = PROJECT_ROOT / it["path"]
        dst = archive_dir / it["path"]
        if src.exists():
            if dst.exists():
                if dst.is_dir():
                    shutil.rmtree(dst)
                else:
                    dst.unlink()
            shutil.move(str(src), str(dst))
            it["archived"] = True
            print(f"Archived: {it['path']} -> _legacy_archive/{it['path']}")
        it["deleted"] = False

    verify_res = run_verify()
    write_report(items, "execute-archive", verify_res)
    print(f"Verification: {'PASS' if verify_res['ok'] else 'FAIL'}")
    return 0 if verify_res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
