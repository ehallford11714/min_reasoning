"""Fetch or verify the two larger checkpoints used for the prospective forgetting experiment."""

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path

from design import MODELS as SNAPSHOTS, ROOT, sha
MODELS={k:v[0]for k,v in SNAPSHOTS.items()}
REV={k:v[1] for k,v in SNAPSHOTS.items()}

ARCHIVE = Path(__file__).resolve().parents[2]
FILES = ("config.json", "tokenizer.json", "model.safetensors")


def manifest(key):
    path = ARCHIVE / ROOT / key / "config.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if (data["checkpoint"], data["revision"]) != (MODELS[key], REV[key]):
        raise ValueError(f"Model or revision mismatch between {path} and design.py")
    entries = data["files"]
    if set(entries) != set(FILES) or any(
        not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in entries.values()
    ):
        raise ValueError(f"Invalid file inventory or SHA-256 in {path}")
    return entries


def verify(path, expected):
    if not path.is_file():
        raise ValueError(f"Missing model file {path}")
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}\nExpected {expected}\nReceived {actual}")


def fetch(key, root, verify_only):
    expected = manifest(key)
    repo = MODELS[key]
    directory = root / repo.split("/")[-1]
    total = 0
    for name in FILES:
        path = directory / name
        if path.exists() or path.is_symlink() or verify_only:
            verify(path, expected[name])
        else:
            url = f"https://huggingface.co/{repo}/resolve/{REV[key]}/{name}"
            print("GET", url, flush=True)
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                part = Path(tmp) / name
                subprocess.run(
                    ["curl", "--disable", "--fail", "--location", "--proto", "=https",
                     "--silent", "--show-error", "--retry", "3", "--connect-timeout", "30",
                     "--output", str(part), url],
                    check=True,
                )
                verify(part, expected[name])
                part.replace(path)
        print("PASS", key, name, expected[name], flush=True)
        total += path.stat().st_size
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("weights"), help="local model root")
    parser.add_argument("--verify-only", action="store_true", help="offline check, no writes or downloads")
    parser.add_argument("keys", nargs="*", help="model keys, default all (" + ", ".join(MODELS) + ")")
    args = parser.parse_args()
    keys = list(dict.fromkeys(args.keys or MODELS))
    for key in keys:
        if key not in MODELS:
            parser.error(f"Unknown model {key!r}. Choose from {', '.join(MODELS)}")
    try:
        total = sum(fetch(key, args.weights, args.verify_only) for key in keys)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Checkpoint verification failed. {error}") from error
    print(f"Verified {len(keys) * len(FILES)} files ({total:,} bytes).")


if __name__ == "__main__":
    main()
