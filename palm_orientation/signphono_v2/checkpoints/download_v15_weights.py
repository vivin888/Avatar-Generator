"""Download and reassemble SignPhono v15 large checkpoints (>100 MB) from GitHub Release `v15-weights`."""
import hashlib
import json
import urllib.request
from pathlib import Path

BASE_URL = "https://github.com/vivin888/Avatar-Generator-FYP--Active_Hybrid_Pipeline/releases/download/v15-weights"
CK_DIR = Path(__file__).resolve().parent


def download_file(url: str, dst: Path):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)


def main():
    man_path = CK_DIR / "v15_weights_manifest.json"
    print("Fetching v15_weights_manifest.json ...")
    download_file(f"{BASE_URL}/v15_weights_manifest.json", man_path)
    manifest = json.loads(man_path.read_text(encoding="utf-8"))

    for fname, info in manifest.items():
        target = CK_DIR / fname
        if target.exists() and target.stat().st_size == info["size"]:
            print(f"[SKIP] {fname} already present ({info['size'] / 1e6:.1f} MB)")
            continue
        print(f"[DOWNLOADING] {fname} ({len(info['parts'])} parts, {info['size'] / 1e6:.1f} MB)...")
        h = hashlib.sha256()
        tmp = CK_DIR / f"{fname}.tmp"
        with open(tmp, "wb") as out:
            for pname in info["parts"]:
                ppath = CK_DIR / pname
                download_file(f"{BASE_URL}/{pname}", ppath)
                data = ppath.read_bytes()
                h.update(data)
                out.write(data)
                ppath.unlink()
        if h.hexdigest() != info["sha256"]:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 mismatch for {fname}!")
        tmp.replace(target)
        print(f"  -> Verified OK: {target.name}")

    man_path.unlink(missing_ok=True)
    print("\nAll SignPhono v15 checkpoints ready in:", CK_DIR)


if __name__ == "__main__":
    main()
