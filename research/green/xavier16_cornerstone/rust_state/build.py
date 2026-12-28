"""Build Rust `x16_state` cdylib into an external out-dir (never commits binaries)."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target-dir", default="")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    target_dir = Path(args.target_dir).resolve() if args.target_dir else (out_dir / "cargo_target")
    cargo = shutil.which("cargo")
    if not cargo:
        print("cargo not found on PATH", file=sys.stderr)
        return 1
    cmd = [cargo, "build", "--release", "--manifest-path", str(HERE / "Cargo.toml"), "--target-dir", str(target_dir)]
    print("BUILD:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)

    is_win = platform.system().lower().startswith("win")
    src_name = "x16_state.dll" if is_win else "libx16_state.so"
    src = target_dir / "release" / src_name
    if not src.is_file():
        print(f"Expected built library missing: {src}", file=sys.stderr)
        return 1
    dst = out_dir / src_name
    shutil.copy2(src, dst)
    print(f"COPIED {dst} ({dst.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
