import argparse
import hashlib
import json
import zipfile
from pathlib import Path

REQUIRED = ("model.safetensors", "config.json", "meta.json")
OPTIONAL = ("tokenizer.json", "tokenizer_meta.json")
DOCS = ("README.md",)
FIXED_TIME = (1980, 1, 1, 0, 0, 0)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def package(export_dir: str | Path, out: str | Path) -> tuple[Path, str]:
    """Zip an exported model folder into out, under a top-level folder named after the archive.

    Timestamps and permissions are fixed, so the same files always give the same archive and checksum.
    """
    export_dir, out = Path(export_dir), Path(out)
    missing = [f for f in REQUIRED if not (export_dir / f).exists()]
    if read_json(export_dir / "meta.json").get("tokenizer", "bpe") == "bpe":
        missing += [f for f in OPTIONAL if not (export_dir / f).exists()]
    files = REQUIRED + tuple(f for f in OPTIONAL + DOCS if (export_dir / f).exists())
    if missing:
        raise SystemExit(f"{export_dir} is missing {missing}: run export.py first")
    out.parent.mkdir(parents=True, exist_ok=True)
    root = out.name.removesuffix(".zip")
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in files:
            info = zipfile.ZipInfo(f"{root}/{name}", date_time=FIXED_TIME)
            info.external_attr = 0o644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, (export_dir / name).read_bytes())
    return out, sha256(out)


def main():
    p = argparse.ArgumentParser(description="Package an exported model folder as a release zip and print its SHA-256.")
    p.add_argument("--export-dir", default="export/tiny")
    p.add_argument("--out", default="dist/tinystories-30m-v1.0.zip")
    args = p.parse_args()
    out, digest = package(args.export_dir, args.out)
    print(f"{out}: {out.stat().st_size:,} bytes ({out.stat().st_size / 2 ** 20:.1f} MiB)")
    print(f"SHA-256: {digest}")
    print(f"{digest}  {out.name}")


if __name__ == "__main__":
    main()
