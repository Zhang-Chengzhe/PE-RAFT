#!/usr/bin/env python3
"""Download a versioned release checkpoint and verify its pinned SHA-256."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    card = json.loads((ROOT / "model_card.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=card["repository"], help="GitHub owner/repository")
    parser.add_argument("--tag", default=card["release_tag"])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--force", action="store_true", help="Replace an existing file that fails verification")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.repo):
        parser.error("--repo must have the form owner/repository")
    info = card["weights"]
    destination = args.output_dir / info["filename"]
    if destination.exists():
        if destination.stat().st_size == info["size_bytes"] and sha256(destination) == info["sha256"]:
            print("Checkpoint verified: {}".format(destination))
            return
        if not args.force:
            parser.exit(1, "Existing checkpoint fails verification; use --force to replace it.\n")
    url = "https://github.com/{}/releases/download/{}/{}".format(
        args.repo, quote(args.tag, safe=""), quote(info["filename"], safe="")
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=str(args.output_dir), prefix=".download-", delete=False) as stream:
            temporary = Path(stream.name)
            with urlopen(url, timeout=60) as response:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    stream.write(block)
        if temporary.stat().st_size != info["size_bytes"] or sha256(temporary) != info["sha256"]:
            raise ValueError("Downloaded checkpoint does not match model_card.json")
        temporary.replace(destination)
        print("Downloaded and verified: {}".format(destination))
    except HTTPError as exc:
        parser.exit(1, "Download failed (HTTP {}); check that the release and weight asset have been published.\n".format(exc.code))
    except (URLError, OSError, ValueError) as exc:
        parser.exit(1, "Download failed: {}\n".format(exc))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


if __name__ == "__main__":
    main()
