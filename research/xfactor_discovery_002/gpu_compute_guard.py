"""Live CPU, RAM, Disk, and NVIDIA GPU compute guard for Cycle 2 experiments.

Checks live hardware metrics BEFORE every stage and enforces strict safety
ceilings so the RTX 4050 GPU and host RAM are never overloaded.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any

import torch


class GPUBudgetExceededError(RuntimeError):
    """Raised when CPU, RAM, disk, or GPU safety floors/ceilings are violated."""


@dataclass(frozen=True)
class GPUComputeBudget:
    min_free_ram_gb: float = 1.0
    min_free_disk_gb: float = 1.0
    min_free_vram_gb: float = 2.0
    max_gpu_temp_c: int = 82
    max_peak_vram_mb: float = 1024.0
    max_stage_seconds: float = 90.0
    max_total_seconds: float = 300.0
    max_storage_mb: float = 25.0


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _get_host_ram_gb() -> tuple[float, float, int]:
    if os.name == "nt":
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return (
                stat.ullTotalPhys / (1024 ** 3),
                stat.ullAvailPhys / (1024 ** 3),
                int(stat.dwMemoryLoad),
            )
    return 0.0, 0.0, 0


def _get_nvidia_smi() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,temperature.gpu,memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        first = out.splitlines()[0].split(",")
        return {
            "gpu_name": first[0].strip(),
            "gpu_util_pct": int(first[1].strip()),
            "gpu_temp_c": int(first[2].strip()),
            "vram_used_mb": float(first[3].strip()),
            "vram_free_mb": float(first[4].strip()),
            "vram_total_mb": float(first[5].strip()),
        }
    except Exception as exc:
        return {"gpu_name": "unavailable", "error": repr(exc)}


def check_live_gpu_and_host(
    budget: GPUComputeBudget | None = None,
    stage_label: str = "pre-run",
    state_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Query live host RAM, disk, and GPU VRAM/temperature before running."""
    cfg = budget or GPUComputeBudget()
    total_ram_gb, free_ram_gb, ram_pct = _get_host_ram_gb()
    disk = shutil.disk_usage(state_dir or Path(__file__).resolve().parent)
    free_disk_gb = disk.free / (1024 ** 3)
    storage_mb = 0.0
    if state_dir is not None and state_dir.exists():
        storage_mb = sum(p.stat().st_size for p in state_dir.rglob("*") if p.is_file()) / (1024 ** 2)

    cuda_ok = torch.cuda.is_available()
    smi = _get_nvidia_smi()
    torch_free_gb = 0.0
    torch_total_gb = 0.0
    if cuda_ok:
        free_b, total_b = torch.cuda.mem_get_info(0)
        torch_free_gb = free_b / (1024 ** 3)
        torch_total_gb = total_b / (1024 ** 3)

    snap = {
        "ram_total_gb": round(total_ram_gb, 2),
        "ram_free_gb": round(free_ram_gb, 2),
        "ram_load_pct": ram_pct,
        "disk_free_gb": round(free_disk_gb, 2),
        "storage_mb": round(storage_mb, 3),
        "cuda_available": cuda_ok,
        "torch_vram_free_gb": round(torch_free_gb, 3),
        "torch_vram_total_gb": round(torch_total_gb, 3),
        **smi,
    }

    if verbose:
        print(
            f"[GPU_COMPUTE_GUARD:{stage_label}] "
            f"RAM free={snap['ram_free_gb']}/{snap['ram_total_gb']} GB | "
            f"Disk free={snap['disk_free_gb']} GB | "
            f"GPU={snap.get('gpu_name')} util={snap.get('gpu_util_pct')}% "
            f"temp={snap.get('gpu_temp_c')}C VRAM_free={snap['torch_vram_free_gb']}/{snap['torch_vram_total_gb']} GB",
            flush=True,
        )

    if free_ram_gb < cfg.min_free_ram_gb:
        raise GPUBudgetExceededError(f"Host free RAM {free_ram_gb:.2f} GB < {cfg.min_free_ram_gb} GB")
    if free_disk_gb < cfg.min_free_disk_gb:
        raise GPUBudgetExceededError(f"Free disk {free_disk_gb:.2f} GB < {cfg.min_free_disk_gb} GB")
    if storage_mb > cfg.max_storage_mb:
        raise GPUBudgetExceededError(f"Artifact storage {storage_mb:.2f} MB > {cfg.max_storage_mb} MB")
    if not cuda_ok:
        raise GPUBudgetExceededError("CUDA not available on RTX 4050 runtime")
    if torch_free_gb < cfg.min_free_vram_gb:
        raise GPUBudgetExceededError(f"Free VRAM {torch_free_gb:.2f} GB < {cfg.min_free_vram_gb} GB")
    temp_c = snap.get("gpu_temp_c")
    if isinstance(temp_c, int) and temp_c > cfg.max_gpu_temp_c:
        raise GPUBudgetExceededError(f"GPU temp {temp_c}C > {cfg.max_gpu_temp_c}C")

    return snap


@dataclass
class GPUBudgetTracker:
    budget: GPUComputeBudget
    checkpoint_path: Path
    _run_start: float = field(default_factory=time.perf_counter, init=False)
    stage_logs: list[dict[str, Any]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    def total_elapsed(self) -> float:
        return time.perf_counter() - self._run_start

    def run_stage(self, name: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        snap = check_live_gpu_and_host(
            self.budget, stage_label=name, state_dir=self.checkpoint_path.parent
        )
        if self.total_elapsed() > self.budget.max_total_seconds:
            raise GPUBudgetExceededError(
                f"Total elapsed {self.total_elapsed():.2f}s > {self.budget.max_total_seconds}s"
            )
        torch.cuda.reset_peak_memory_stats(0)
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        torch.cuda.synchronize(0)
        dt = time.perf_counter() - t0
        peak_vram_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
        torch.cuda.empty_cache()

        if dt > self.budget.max_stage_seconds:
            raise GPUBudgetExceededError(f"Stage '{name}' took {dt:.2f}s > {self.budget.max_stage_seconds}s")
        if peak_vram_mb > self.budget.max_peak_vram_mb:
            raise GPUBudgetExceededError(
                f"Stage '{name}' peak VRAM {peak_vram_mb:.2f} MB > {self.budget.max_peak_vram_mb} MB"
            )

        self.stage_logs.append(
            {
                "stage": name,
                "elapsed_s": round(dt, 4),
                "peak_vram_mb": round(peak_vram_mb, 3),
                "pre_free_ram_gb": snap["ram_free_gb"],
                "pre_free_vram_gb": snap["torch_vram_free_gb"],
                "pre_gpu_temp_c": snap.get("gpu_temp_c"),
            }
        )
        return result

    def save_checkpoint(self, payload: dict[str, Any]) -> None:
        data = {
            "total_elapsed_s": round(self.total_elapsed(), 4),
            "stage_logs": self.stage_logs,
            "payload": payload,
        }
        tmp = self.checkpoint_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.checkpoint_path)
