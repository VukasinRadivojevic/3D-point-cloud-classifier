"""Preuzima zvaničnu ModelNet arhivu sa Prinstona u data/raw."""

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

URLS = {
    "modelnet10": "http://3dvision.princeton.edu/projects/2014/3DShapeNets/ModelNet10.zip",
    "modelnet40": "http://modelnet.cs.princeton.edu/ModelNet40.zip",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=URLS)
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()

    target = args.out / f"{args.dataset}.zip"
    if target.exists():
        print(f"Već postoji: {target}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(URLS[args.dataset], timeout=60) as response, partial.open("wb") as file:
        shutil.copyfileobj(response, file, length=1 << 20)
    if not zipfile.is_zipfile(partial):
        raise SystemExit(f"Preuzimanje nije potpuno: {partial}")
    partial.rename(target)
    print(f"Sačuvano: {target}")


if __name__ == "__main__":
    main()
