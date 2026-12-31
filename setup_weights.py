#!/usr/bin/env python3
"""
One-command weight downloader for SiGML-Generator.

Downloads the two large checkpoint bundles that exceed GitHub's 100 MB file limit:
  1. SignPhono v15 Palm Orientation ensemble (~618 MB, from GitHub Release `v15-weights`)
  2. Official HaMeR 3D hand reconstruction checkpoint `hamer.ckpt` (~2.69 GB, from HuggingFace)

Usage:
    python setup_weights.py
"""
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HAMER_CKPT = ROOT / "palm_orientation" / "hamer" / "_DATA" / "hamer_ckpts" / "checkpoints" / "hamer.ckpt"
HAMER_URL = "https://huggingface.co/spaces/geopavlakos/HaMeR/resolve/main/_DATA/hamer_ckpts/checkpoints/hamer.ckpt"
V15_SCRIPT = ROOT / "palm_orientation" / "signphono_v2" / "checkpoints" / "download_v15_weights.py"


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 2_000_000_000:
        print(f"[OK] Already downloaded: {dest} ({dest.stat().st_size / 1e9:.2f} GB)")
        return

    tmp = dest.with_suffix(".ckpt.part")
    print(f"[Downloading] {url}")
    print(f"           -> {dest}")

    req = urllib.request.Request(url, headers={"User-Agent": "SiGML-Generator-Setup/1.0"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", "0"))
        done = 0
        chunk_size = 4 * 1024 * 1024  # 4 MB
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = 100.0 * done / total
                print(f"\r  Progress: {done / 1e9:.2f} / {total / 1e9:.2f} GB ({pct:5.1f}%)", end="", flush=True)
            else:
                print(f"\r  Downloaded: {done / 1e9:.2f} GB", end="", flush=True)
    print()
    tmp.replace(dest)
    print(f"[OK] Saved {dest} ({dest.stat().st_size / 1e9:.2f} GB)")


def main() -> None:
    print("=== Step 1/2: Downloading SignPhono v15 Palm Orientation weights ===")
    subprocess.run([sys.executable, str(V15_SCRIPT)], check=True)

    print("\n=== Step 2/2: Downloading official HaMeR 3D checkpoint (hamer.ckpt) ===")
    download_file(HAMER_URL, HAMER_CKPT)

    print("\n[DONE] All required checkpoints are ready! Test the pipeline with:")
    print("  python run_sigml_generator.py sample_videos/1000_WAAGE1A.mp4 --lang DGS --out-sigml out.sigml")


if __name__ == "__main__":
    main()
