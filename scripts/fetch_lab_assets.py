"""Install only the predefined public benchmark artifacts, verifying each digest."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.request import urlopen

from vectorbench.race.bench.datasets import SCIFACT_SHA, SCIFACT_URL, file_digest
from vectorbench.race.bench.models import MODELS, folder


def fetch(url, destination, expected, limit):
    if destination.is_file() and destination.stat().st_size <= limit and file_digest(destination) == expected:
        print(f"Verified cached {destination.name}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        partial = Path(output.name)
        try:
            received = 0
            deadline = monotonic() + 180
            with urlopen(url, timeout=15) as response:
                while block := response.read(256 * 1024):
                    received += len(block)
                    if received > limit or monotonic() > deadline:
                        raise ValueError("artifact exceeded the byte or time limit")
                    output.write(block)
            output.close()
            if file_digest(partial) != expected:
                raise ValueError(f"{destination.name} failed SHA-256 verification")
            partial.replace(destination)
            print(f"Fetched and verified {destination.name}")
        finally:
            partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("artifacts/lab-assets"))
    parser.add_argument("items", nargs="+", choices=("minilm", "bge", "e5", "scifact"))
    args = parser.parse_args()
    for item in dict.fromkeys(args.items):
        if item == "scifact":
            fetch(SCIFACT_URL, args.assets / "scifact.zip", SCIFACT_SHA, 12_000_000)
            continue
        spec = MODELS[item]
        target = folder(args.assets, item)
        if item == "minilm" and not target.is_dir():
            target = args.assets / item
        base = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}"
        for name, expected in spec["sha256"].items():
            remote = spec["graph"] if name.endswith(".onnx") else name
            fetch(f"{base}/{remote}", target / name, expected, 140_000_000 if name.endswith(".onnx") else 2_000_000)


if __name__ == "__main__":
    main()
