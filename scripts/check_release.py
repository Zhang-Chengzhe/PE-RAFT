#!/usr/bin/env python3
"""Offline validation of a staged source release and its optional local weights."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {".git", "__pycache__", "build", "dist", "weights"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-weights", action="store_true")
    parser.add_argument("--check-model", action="store_true", help="Also import the model and strictly load local parameters on CPU")
    args = parser.parse_args()
    card = json.loads((ROOT / "model_card.json").read_text())
    count = 0
    for path in ROOT.rglob("*.py"):
        if not EXCLUDED.intersection(path.relative_to(ROOT).parts):
            syntax_options = {"feature_version": 7} if sys.version_info >= (3, 8) else {}
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path), **syntax_options)
            count += 1
    print("Python syntax checked: {} files".format(count))
    info = card["weights"]
    path = ROOT / "weights" / info["filename"]
    if path.exists():
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if path.stat().st_size != info["size_bytes"] or digest.hexdigest() != info["sha256"]:
            raise ValueError("Local weights do not match model_card.json")
        manifest = ROOT / "weights" / "SHA256SUMS"
        if manifest.read_text().split() != [info["sha256"], info["filename"]]:
            raise ValueError("SHA256SUMS does not match model_card.json")
        print("Local weights and SHA256SUMS verified")
    elif args.require_weights:
        raise FileNotFoundError(str(path))
    else:
        print("Weights absent; download them before inference")
    if args.check_model:
        import torch
        sys.path.insert(0, str(ROOT))
        from inference import build_model, load_model_checkpoint
        config = argparse.Namespace(**card["model_config"], mixed_precision=False)
        model = build_model(config)
        load_model_checkpoint(model, str(path), device=torch.device("cpu"), strict=True)
        print("Model parameters loaded strictly on CPU; no CUDA forward pass was run")
    if "file://" in (ROOT / "environment-tested.txt").read_text():
        raise ValueError("environment-tested.txt contains nonportable local package paths")
    if (ROOT / ".git").exists():
        output = subprocess.check_output(["git", "ls-files", "-z"], cwd=str(ROOT))
        for raw in output.split(b"\0"):
            if not raw:
                continue
            name = raw.decode()
            if name.startswith(("weights/", "inputs/", "outputs/", "runs/", "checkpoints")) or name.endswith((".pth", ".pt", ".nii", ".nii.gz", ".so", ".pyc")):
                raise ValueError("Unexpected binary/data file in Git index: {}".format(name))
            if (ROOT / name).stat().st_size > 5 * 1024 * 1024:
                raise ValueError("Unexpected large source file: {}".format(name))
        print("Git index checked: source and documentation only")
    print("Offline release checks passed; GPU execution is a separate check.")


if __name__ == "__main__":
    main()
