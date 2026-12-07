"""Download the public datasets the project uses and record what was fetched.

    python -m resortgpt.data.download            # fetch every `auto` source not yet on disk
    python -m resortgpt.data.download --force    # fetch again

Writes data/external/<file> plus data/external/MANIFEST.json (url, size, sha256, date, license),
so anyone can see exactly which data a result was built from.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx

from resortgpt.common.config import project_root
from resortgpt.common.logging import get_logger
from resortgpt.data.sources import SOURCES, DataSource

log = get_logger(__name__)
EXTERNAL_DIR = Path("data/external")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(source: DataSource, out_dir: Path, force: bool = False) -> dict:
    target = out_dir / source.filename
    if target.exists() and not force:
        log.info("%s already present (%s)", source.key, target.name)
    else:
        log.info("Downloading %s from %s", source.key, source.url)
        tmp = target.with_suffix(target.suffix + ".part")
        with httpx.stream("GET", source.url, follow_redirects=True, timeout=120) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes():
                    fh.write(chunk)
        tmp.replace(target)
    return {
        "key": source.key,
        "file": target.name,
        "url": source.url,
        "bytes": target.stat().st_size,
        "sha256": _sha256(target),
        "license": source.license,
        "citation": source.citation,
        "used_for": source.used_for,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = parser.parse_args(argv)

    out_dir = project_root() / EXTERNAL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    for source in SOURCES:
        if source.method == "auto":
            manifest[source.key] = fetch(source, out_dir, force=args.force)
        elif source.method == "manual":
            present = (out_dir / source.filename).exists()
            log.info("%s: %s. %s", source.key, "present" if present else "not downloaded (manual)", source.instructions)

    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.info("Manifest written to %s", manifest_path.relative_to(project_root()))


if __name__ == "__main__":
    main()
