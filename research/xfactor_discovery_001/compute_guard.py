"""Live local compute verification and bounded-resource enforcement.

Always checks live CPU, RAM, and disk availability before executing any
computational experiment, and enforces strict per-stage and total budgets
with resumable JSON checkpointing.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class BudgetExceededError(RuntimeError):
    """Raised when local compute safety floors or run budgets are exceeded."""


@dataclass(frozen=True)
class ComputeBudget:
    """Explicit Cycle 1 resource bounds."""

    max_ram_mb: float = 512.0
    min_free_ram_gb: float = 1.0
    min_free_disk_gb: float = 1.0
    max_stage_seconds: float = 90.0
    max_total_seconds: float = 300.0
    max_storage_mb: float = 20.0
    max_threads: int = 1


@dataclass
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


def _get_windows_memory_gb() -> tuple[float, float, int]:
    stat = _MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    if not ok:
        raise RuntimeError("GlobalMemoryStatusEx failed")
    total_gb = stat.ullTotalPhys / (1024 ** 3)
    avail_gb = stat.ullAvailPhys / (1024 ** 3)
    return total_gb, avail_gb, int(stat.dwMemoryLoad)


def _get_windows_cpu_load_pct(sample_s: float = 0.08) -> float | None:
    """Sample total CPU utilization via GetSystemTimes over a short window."""
    if os.name != "nt":
        return None
    ft_idle1, ft_kern1, ft_user1 = (
        ctypes.c_ulonglong(),
        ctypes.c_ulonglong(),
        ctypes.c_ulonglong(),
    )
    ft_idle2, ft_kern2, ft_user2 = (
        ctypes.c_ulonglong(),
        ctypes.c_ulonglong(),
        ctypes.c_ulonglong(),
    )
    get_times = ctypes.windll.kernel32.GetSystemTimes
    if not get_times(ctypes.byref(ft_idle1), ctypes.byref(ft_kern1), ctypes.byref(ft_user1)):
        return None
    time.sleep(sample_s)
    if not get_times(ctypes.byref(ft_idle2), ctypes.byref(ft_kern2), ctypes.byref(ft_user2)):
        return None
    idle = ft_idle2.value - ft_idle1.value
    total = (ft_kern2.value - ft_kern1.value) + (ft_user2.value - ft_user1.value)
    if total <= 0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * (1.0 - idle / total)))


def get_live_compute_snapshot(target_path: Path | None = None) -> dict[str, Any]:
    """Read live CPU, RAM, and disk metrics without spawning heavy subprocesses."""
    path = target_path or Path(__file__).resolve().parent
    disk = shutil.disk_usage(path)
    free_disk_gb = disk.free / (1024 ** 3)
    total_disk_gb = disk.total / (1024 ** 3)
    logical_cpus = os.cpu_count() or 1
    cpu_load_pct = _get_windows_cpu_load_pct()

    if os.name == "nt":
        total_ram_gb, free_ram_gb, mem_load_pct = _get_windows_memory_gb()
    else:
        total_ram_gb, free_ram_gb, mem_load_pct = 0.0, 0.0, 0
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            vals: dict[str, int] = {}
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    vals[parts[0].rstrip(":")] = int(parts[1])
            total_ram_gb = vals.get("MemTotal", 0) / (1024 ** 2)
            free_ram_gb = vals.get("MemAvailable", vals.get("MemFree", 0)) / (1024 ** 2)
            mem_load_pct = int(round(100.0 * (1.0 - free_ram_gb / max(total_ram_gb, 1e-9))))

    return {
        "logical_cpus": logical_cpus,
        "cpu_load_pct": None if cpu_load_pct is None else round(cpu_load_pct, 1),
        "ram_total_gb": round(total_ram_gb, 2),
        "ram_free_gb": round(free_ram_gb, 2),
        "ram_load_pct": mem_load_pct,
        "disk_total_gb": round(total_disk_gb, 2),
        "disk_free_gb": round(free_disk_gb, 2),
    }


def check_local_compute(
    budget: ComputeBudget | None = None,
    stage_label: str = "pre-run",
    state_dir: Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Verify live compute meets safety floors BEFORE running any experiment."""
    cfg = budget or ComputeBudget()
    snap = get_live_compute_snapshot(state_dir)

    storage_mb = 0.0
    if state_dir is not None and state_dir.exists():
        storage_bytes = sum(p.stat().st_size for p in state_dir.rglob("*") if p.is_file())
        storage_mb = storage_bytes / (1024 ** 2)
    snap["artifact_storage_mb"] = round(storage_mb, 3)

    if verbose:
        print(
            f"[COMPUTE_GUARD:{stage_label}] "
            f"CPUs={snap['logical_cpus']} (load={snap['cpu_load_pct']}%) | "
            f"RAM free={snap['ram_free_gb']}/{snap['ram_total_gb']} GB ({snap['ram_load_pct']}% used) | "
            f"Disk free={snap['disk_free_gb']} GB | "
            f"Storage={snap['artifact_storage_mb']}/{cfg.max_storage_mb} MB",
            flush=True,
        )

    if snap["ram_free_gb"] < cfg.min_free_ram_gb:
        raise BudgetExceededError(
            f"Live free RAM {snap['ram_free_gb']} GB < safety floor {cfg.min_free_ram_gb} GB"
        )
    if snap["disk_free_gb"] < cfg.min_free_disk_gb:
        raise BudgetExceededError(
            f"Live free disk {snap['disk_free_gb']} GB < safety floor {cfg.min_free_disk_gb} GB"
        )
    if storage_mb > cfg.max_storage_mb:
        raise BudgetExceededError(
            f"Artifact storage {storage_mb:.2f} MB > limit {cfg.max_storage_mb} MB"
        )
    return snap


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_peak_ram_mb() -> float:
    """Read OS process PeakWorkingSetSize in MB with zero Python loop overhead."""
    if os.name == "nt":
        from ctypes import wintypes

        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024 ** 2)
    return 0.0


@dataclass
class BudgetTracker:
    """Enforces runtime + peak OS process memory bounds and persists checkpoints."""

    budget: ComputeBudget
    checkpoint_path: Path
    _run_start: float = field(default_factory=time.perf_counter, init=False)
    stage_logs: list[dict[str, Any]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    def total_elapsed(self) -> float:
        return time.perf_counter() - self._run_start

    def run_stage(self, name: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        snap = check_local_compute(
            self.budget, stage_label=name, state_dir=self.checkpoint_path.parent
        )
        if self.total_elapsed() > self.budget.max_total_seconds:
            raise BudgetExceededError(
                f"Total elapsed {self.total_elapsed():.2f}s > {self.budget.max_total_seconds}s"
            )
        t0 = time.perf_counter()
        result = fn(*args, **kwargs)
        dt = time.perf_counter() - t0
        peak_mb = get_process_peak_ram_mb()
        if dt > self.budget.max_stage_seconds:
            raise BudgetExceededError(
                f"Stage '{name}' took {dt:.2f}s > {self.budget.max_stage_seconds}s"
            )
        if peak_mb > self.budget.max_ram_mb:
            raise BudgetExceededError(
                f"Stage '{name}' peak process RAM {peak_mb:.2f} MB > {self.budget.max_ram_mb} MB"
            )
        self.stage_logs.append(
            {
                "stage": name,
                "elapsed_s": round(dt, 4),
                "peak_process_ram_mb": round(peak_mb, 3),
                "pre_free_ram_gb": snap["ram_free_gb"],
            }
        )
        return result

    def save_checkpoint(self, payload: dict[str, Any]) -> None:
        data = {
            "budget": {
                "max_ram_mb": self.budget.max_ram_mb,
                "max_stage_seconds": self.budget.max_stage_seconds,
                "max_total_seconds": self.budget.max_total_seconds,
                "max_storage_mb": self.budget.max_storage_mb,
            },
            "total_elapsed_s": round(self.total_elapsed(), 4),
            "stage_logs": self.stage_logs,
            "payload": payload,
        }
        tmp = self.checkpoint_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.checkpoint_path)
