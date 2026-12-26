"""Build helper for pure C++20 Xavier 12 (`xavier12_cpp.exe` + `xavier12_cpp.dll`).

Builds binaries strictly OUTSIDE Git into the requested `--out` directory using
`ziglang c++` (default when installed), or system `clang++` / `g++`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys


SRC_DIR = Path(__file__).resolve().parent


def find_compiler() -> list[str]:
    # Prefer bundled ziglang clang++ (reproducible C++20 across Windows/Linux)
    try:
        import ziglang  # noqa: F401
        return [sys.executable, "-m", "ziglang", "c++"]
    except Exception:
        pass
    for name in ("clang++", "g++"):
        path = shutil.which(name)
        if path:
            return [path]
    raise RuntimeError("No C++20 compiler found. Install `ziglang` via pip or add clang++/g++ to PATH.")


def build_xavier12_cpp(out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cc = find_compiler()

    is_win = sys.platform.startswith("win")
    exe = out / ("xavier12_cpp.exe" if is_win else "xavier12_cpp")
    dll = out / ("xavier12_cpp.dll" if is_win else "libxavier12_cpp.so")

    flags = ["-std=c++20", "-O3", "-march=native", "-DNDEBUG", "-Wall", "-Wextra", "-Wno-sign-compare"]
    if not is_win:
        flags.append("-fPIC")

    exe_cmd = [*cc, *flags, str(SRC_DIR / "main.cpp"), "-o", str(exe)]
    dll_cmd = [*cc, *flags, "-shared", str(SRC_DIR / "capi.cpp"), "-o", str(dll)]

    print("[build] Compiling", exe.name, "with", " ".join(cc), flush=True)
    subprocess.check_call(exe_cmd)
    print("[build] Compiling", dll.name, "with", " ".join(cc), flush=True)
    subprocess.check_call(dll_cmd)
    return exe, dll


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    exe, dll = build_xavier12_cpp(args.out)
    print(f"[build] OK: exe={exe} ({exe.stat().st_size} B) dll={dll} ({dll.stat().st_size} B)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
