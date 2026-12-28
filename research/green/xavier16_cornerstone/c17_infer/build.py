"""Build pure C17 `x16c_infer` shared library into an external out-dir."""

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
    ap.add_argument("--target", default="", help="Optional ziglang cross target, e.g. x86_64-linux-gnu")
    ap.add_argument("--werror", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    is_win = platform.system().lower().startswith("win")
    is_linux_cross = "linux" in args.target
    lib_name = "libx16c_infer.so" if (is_linux_cross or not is_win) else "x16c_infer.dll"
    out_lib = out_dir / lib_name
    src = HERE / "x16c_infer.c"

    gcc = shutil.which("gcc")
    if gcc and not args.target and not is_win:
        cmd = [gcc, "-std=c17", "-O3", "-march=native", "-Wall", "-Wextra", "-D_POSIX_C_SOURCE=200809L", "-shared", "-fPIC", str(src), "-lm", "-o", str(out_lib)]
    else:
        cmd = [sys.executable, "-m", "ziglang", "cc", "-std=c17", "-O3", "-Wall", "-Wextra", "-D_POSIX_C_SOURCE=200809L"]
        if args.target:
            cmd += ["-target", args.target]
        if args.werror:
            cmd += ["-Werror"]
        if is_linux_cross or not is_win:
            cmd += ["-shared", "-fPIC", str(src), "-lm", "-o", str(out_lib)]
        else:
            cmd += ["-shared", str(src), "-o", str(out_lib)]
    print("BUILD:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)
    print(f"BUILT {out_lib} ({out_lib.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
