"""Reproducible pure-C17 builder for Xavier 15 (`xavier15`, `xavier15_infer`, `.dll`/`.so`, UBSan)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INC = HERE / "include"
SRC = HERE / "src"

INFER_SRCS = ["x15_arena.c", "x15_ops_ref.c", "x15_ops_avx2.c", "x15_model.c", "x15_infer.c", "x15_infer_cli.c"]
CORE_SRCS = ["x15_arena.c", "x15_ops_ref.c", "x15_ops_avx2.c", "x15_continual.c", "x15_model.c", "x15_trainer.c", "x15_cuda.c"]


def _find_cc() -> list[str]:
    if shutil.which("clang"):
        return ["clang"]
    if shutil.which("gcc"):
        return ["gcc"]
    subprocess.check_call([sys.executable, "-m", "ziglang", "cc", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return [sys.executable, "-m", "ziglang", "cc"]


def _run(cmd: list[str]) -> None:
    print("BUILD:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--with-ubsan", action="store_true")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cc = _find_cc()
    is_win = sys.platform.startswith("win")
    exe_ext = ".exe" if is_win else ""
    dll_name = "xavier15.dll" if is_win else "libxavier15.so"

    posix_defs = [] if is_win else ["-D_POSIX_C_SOURCE=200809L"]
    base_flags = ["-std=c17", "-O3", "-march=native", "-Wall", "-Wextra", "-Wno-unused-parameter"] + posix_defs + [f"-I{INC}"]
    link_flags = [] if is_win else ["-lm", "-lpthread", "-ldl"]

    _run(cc + base_flags + [str(SRC / s) for s in CORE_SRCS] + [str(SRC / "x15_cli.c")] + link_flags + ["-o", str(out / f"xavier15{exe_ext}")])
    _run(cc + base_flags + [str(SRC / s) for s in INFER_SRCS] + link_flags + ["-o", str(out / f"xavier15_infer{exe_ext}")])
    sh_flags = ["-shared"] if is_win else ["-shared", "-fPIC"]
    _run(cc + base_flags + sh_flags + [str(SRC / s) for s in CORE_SRCS] + [str(SRC / "x15_capi.c")] + link_flags + ["-o", str(out / dll_name)])

    if args.with_ubsan:
        ub_flags = ["-std=c17", "-O1", "-g", "-fsanitize=undefined", "-fno-omit-frame-pointer"] + posix_defs + [f"-I{INC}"]
        _run(cc + ub_flags + [str(SRC / s) for s in CORE_SRCS] + [str(SRC / "x15_cli.c")] + link_flags + ["-o", str(out / f"xavier15_ubsan{exe_ext}")])

    print(f"BUILT Xavier 15 C17 targets in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
