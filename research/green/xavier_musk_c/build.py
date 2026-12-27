"""Reproducible pure-C17 builder for Xavier Musk (`xavier_musk`, `xavier_musk_infer`, `.dll`/`.so`, UBSan)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INC = HERE / "include"
SRC = HERE / "src"

INFER_SRCS = [
    "musk_arena.c",
    "musk_ops_ref.c",
    "musk_ops_avx2.c",
    "musk_seq.c",
    "musk_infer.c",
    "musk_infer_cli.c",
]
CORE_SRCS = [
    "musk_arena.c",
    "musk_ops_ref.c",
    "musk_ops_avx2.c",
    "musk_continual.c",
    "musk_seq.c",
    "musk_trainer.c",
    "musk_cuda.c",
]


def _find_cc() -> list[str]:
    if shutil.which("clang"):
        return ["clang"]
    if shutil.which("gcc"):
        return ["gcc"]
    # Portable fallback: ziglang cc (Clang 22 on Windows!)
    try:
        subprocess.check_call([sys.executable, "-m", "ziglang", "cc", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return [sys.executable, "-m", "ziglang", "cc"]
    except (subprocess.SubprocessError, OSError):
        raise RuntimeError("No C17 compiler found (clang, gcc, or python -m ziglang cc)")


def _run(cmd: list[str]) -> None:
    print("BUILD:", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="Output dir strictly outside Git")
    ap.add_argument("--with-ubsan", action="store_true")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cc = _find_cc()
    is_win = sys.platform.startswith("win")
    exe_ext = ".exe" if is_win else ""
    dll_name = "xavier_musk.dll" if is_win else "libxavier_musk.so"

    base_flags = ["-std=c17", "-O3", "-march=native", "-Wall", "-Wextra", "-Wno-unused-parameter", f"-I{INC}"]
    link_flags = ["-lm"] if not is_win else []
    if not is_win:
        link_flags += ["-lpthread", "-ldl"]

    # 1. Full CLI executable
    _run(cc + base_flags + [str(SRC / s) for s in CORE_SRCS] + [str(SRC / "musk_cli.c")] + link_flags + ["-o", str(out / f"xavier_musk{exe_ext}")])

    # 2. Standalone inference-only executable (ZERO trainer / optimizer / CUDA linked!)
    _run(cc + base_flags + [str(SRC / s) for s in INFER_SRCS] + link_flags + ["-o", str(out / f"xavier_musk_infer{exe_ext}")])

    # 3. C-ABI shared library
    sh_flags = ["-shared"] if is_win else ["-shared", "-fPIC"]
    _run(cc + base_flags + sh_flags + [str(SRC / s) for s in CORE_SRCS] + [str(SRC / "musk_capi.c")] + link_flags + ["-o", str(out / dll_name)])

    # 4. Optional UBSan sanitizer build (O1 + debug info + undefined behavior traps)
    if args.with_ubsan:
        ub_flags = ["-std=c17", "-O1", "-g", "-fsanitize=undefined", "-fno-omit-frame-pointer", f"-I{INC}"]
        _run(cc + ub_flags + [str(SRC / s) for s in CORE_SRCS] + [str(SRC / "musk_cli.c")] + link_flags + ["-o", str(out / f"xavier_musk_ubsan{exe_ext}")])

    print(f"BUILT Xavier Musk C17 targets in {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
