"""Build helper for pure Rust Xavier Iron (`xavier_iron.exe` + `xavier_iron.dll`).

Builds binaries strictly OUTSIDE Git into `--out` using `cargo build --release`
with `-C target-cpu=native -C opt-level=3` (zero external crates).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


SRC_DIR = Path(__file__).resolve().parent


def find_cargo() -> Path:
    found = shutil.which("cargo")
    if found:
        return Path(found)
    candidate = Path.home() / ".cargo" / "bin" / ("cargo.exe" if sys.platform.startswith("win") else "cargo")
    if candidate.is_file():
        return candidate
    raise RuntimeError("No `cargo` compiler found. Install Rust via rustup or add ~/.cargo/bin to PATH.")


def build_xavier_iron(out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cargo = find_cargo()
    target_dir = out / "cargo_target"

    env = os.environ.copy()
    cargo_bin = str(cargo.parent)
    env["PATH"] = cargo_bin + os.pathsep + env.get("PATH", "")
    # Enable native SIMD (AVX2+FMA) and static libgcc/libstdc++ avoidance on GNU Windows
    rustflags = env.get("RUSTFLAGS", "").strip()
    extra = "-C target-cpu=native -C opt-level=3"
    if sys.platform.startswith("win"):
        # Ensure standalone DLL without requiring external MinGW runtime DLLs if possible
        extra += " -C link-arg=-static-libgcc"
    env["RUSTFLAGS"] = (rustflags + " " + extra).strip()

    cmd = [
        str(cargo),
        "build",
        "--release",
        "--offline" if False else "--locked" if (SRC_DIR / "Cargo.lock").is_file() else "--release",
        "--manifest-path",
        str(SRC_DIR / "Cargo.toml"),
        "--target-dir",
        str(target_dir),
    ]
    # Deduplicate `--release`
    dedup: list[str] = []
    for tok in cmd:
        if tok == "--release" and "--release" in dedup:
            continue
        dedup.append(tok)

    print("[build] Compiling xavier_iron (pure Rust, zero deps):", " ".join(dedup), flush=True)
    subprocess.check_call(dedup, env=env)

    is_win = sys.platform.startswith("win")
    exe_name = "xavier_iron.exe" if is_win else "xavier_iron"
    dll_name = "xavier_iron.dll" if is_win else "libxavier_iron.so"

    rel_dir = target_dir / "release"
    exe_src = rel_dir / exe_name
    dll_src = rel_dir / dll_name
    if not exe_src.is_file() or not dll_src.is_file():
        raise FileNotFoundError(f"Expected build artifacts missing under {rel_dir}")

    exe_dst = out / exe_name
    dll_dst = out / dll_name
    shutil.copy2(exe_src, exe_dst)
    shutil.copy2(dll_src, dll_dst)
    return exe_dst, dll_dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    exe, dll = build_xavier_iron(args.out)
    print(f"[build] OK: exe={exe} ({exe.stat().st_size} B) dll={dll} ({dll.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
