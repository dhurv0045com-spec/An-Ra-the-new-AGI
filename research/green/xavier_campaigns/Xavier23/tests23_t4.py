"""Regression & real-GPU verification tests for Xavier 23 Dual-GPU (2xT4) suite."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audit23 import audit_archive
from build23_t4 import build_notebook
from launch23_t4 import build_lpt_job_specs, restore_resume_inputs, run_t4_campaign
from prepare_data23 import prepare_corpus
from tokenizer23 import Xavier23Tokenizer
from train23_t4 import run_x23_t4_job


def _prepare_smoke_data(data_dir: Path) -> tuple[Xavier23Tokenizer, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    prepare_corpus(mode="smoke", out_dir=data_dir, vocab_size=384)
    tok = Xavier23Tokenizer.load(data_dir / "tokenizer_artifact.json")
    return (
        tok,
        dict(np.load(data_dir / "shard_train.npz")),
        dict(np.load(data_dir / "shard_val.npz")),
        dict(np.load(data_dir / "shard_test.npz")),
    )


def test_t4_fp16_amp_forward_backward_and_oom_safe() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tok, tr, va, te = _prepare_smoke_data(root / "data")
        has_cuda = bool(torch.cuda.is_available())
        for rec in ("reference", "integrated"):
            res = run_x23_t4_job(
                job_id=f"x23-tiny-2003-{rec}",
                size_m="tiny",
                seed=2003,
                recipe=rec,
                cycles=1,
                out_dir=root / f"job_{rec}",
                tok=tok,
                train_shard=tr,
                val_shard=va,
                test_shard=te,
                source_commit="test-t4",
                mode="smoke",
                effective_batch=8,
                microbatch_size=4,
                eval_n_per_family=1,
                eval_max_windows=1,
                run_gauntlet_checks=True,
            )
            assert res["nonfinite_events"] == 0, res
            assert res["successful_updates"] == 5
            assert res["real_windows"] == 4 * res["skill_episodes"]
            assert res["stage0"]["preflight_passed"] is True, res["stage0"]
            assert res["stage0"]["has_adapter_error"] is False, res["stage0"]
            assert res["stage1"]["has_adapter_error"] is False, res["stage1"]
            assert res["eval_summary"]["cache_parity_exact"] is True
            assert (root / f"job_{rec}" / "final.pt").is_file()
            assert not (root / f"job_{rec}" / "resume_exact.pt").exists()
            if has_cuda:
                assert res["fp16_amp"] is True
                assert res["peak_vram_mb"] > 0.0
                assert res["accelerator_backend"] == "cuda_t4x2"
            else:
                assert res["honesty_tag"] == "CUDA_UNMEASURED_ON_CPU_HOST"


def test_t4_interrupt_resume_and_zip_restore() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        data_dir = root / "data"
        tok, tr, va, te = _prepare_smoke_data(data_dir)

        r_ref = run_x23_t4_job(
            job_id="x23-t4-ref",
            size_m="tiny",
            seed=2003,
            recipe="integrated",
            cycles=1,
            out_dir=root / "ref",
            tok=tok,
            train_shard=tr,
            val_shard=va,
            test_shard=te,
            source_commit="test-t4",
            mode="smoke",
            effective_batch=8,
            microbatch_size=4,
            eval_n_per_family=1,
            eval_max_windows=1,
            run_gauntlet_checks=False,
        )

        # Interrupt at step 2 inside an isolated subprocess
        res_dir = root / "res"
        env = dict(os.environ)
        env["X23_INTERRUPT_STEP"] = "2"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        code = (
            f"import sys; sys.path.insert(0, r'{HERE}'); sys.path.insert(0, r'{REPO_ROOT}');"
            "from pathlib import Path; import numpy as np;"
            "from tokenizer23 import Xavier23Tokenizer; from train23_t4 import run_x23_t4_job;"
            f"d=Path(r'{data_dir}'); tok=Xavier23Tokenizer.load(d/'tokenizer_artifact.json');"
            "tr=dict(np.load(d/'shard_train.npz')); va=dict(np.load(d/'shard_val.npz')); te=dict(np.load(d/'shard_test.npz'));"
            f"run_x23_t4_job(job_id='x23-t4-ref', size_m='tiny', seed=2003, recipe='integrated', cycles=1, out_dir=Path(r'{res_dir}'), tok=tok, train_shard=tr, val_shard=va, test_shard=te, source_commit='test-t4', mode='smoke', effective_batch=8, microbatch_size=4, eval_n_per_family=1, eval_max_windows=1, run_gauntlet_checks=False)"
        )
        proc = subprocess.run([sys.executable, "-c", code], check=False, env=env, capture_output=True, text=True)
        assert proc.returncode == 75, f"expected exit 75, got {proc.returncode}: {proc.stderr}"
        assert (res_dir / "resume_exact.pt").is_file()

        # Test weights_only=True load and XAVIER23_T4_RESUME.zip restore into fresh directory
        ck = torch.load(str(res_dir / "resume_exact.pt"), map_location="cpu", weights_only=True)
        assert int(ck["meta"]["step"]) == 2
        res_zip = root / "XAVIER23_T4_RESUME.zip"
        with zipfile.ZipFile(res_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(res_dir / "resume_exact.pt", arcname="jobs/x23-t4-ref/resume_exact.pt")

        fresh_out = root / "fresh_out"
        restored = restore_resume_inputs([res_zip], fresh_out)
        assert restored["restored_in_progress"] == ["x23-t4-ref@step2"], restored

        r_res = run_x23_t4_job(
            job_id="x23-t4-ref",
            size_m="tiny",
            seed=2003,
            recipe="integrated",
            cycles=1,
            out_dir=fresh_out / "jobs" / "x23-t4-ref",
            tok=tok,
            train_shard=tr,
            val_shard=va,
            test_shard=te,
            source_commit="test-t4",
            mode="smoke",
            effective_batch=8,
            microbatch_size=4,
            eval_n_per_family=1,
            eval_max_windows=1,
            run_gauntlet_checks=False,
        )
        assert r_res["prefix_sha256"] == r_ref["prefix_sha256"], "Prefix SHA mismatch after resume!"
        sd_ref = torch.load(str(root / "ref" / "final.pt"), map_location="cpu", weights_only=True)["model"]
        sd_res = torch.load(str(fresh_out / "jobs" / "x23-t4-ref" / "final.pt"), map_location="cpu", weights_only=True)["model"]
        max_diff = max(float((sd_ref[k].float() - sd_res[k].float()).abs().max().item()) for k in sd_ref)
        tol = 1e-4 if torch.cuda.is_available() else 0.0
        assert max_diff <= tol, f"Weight parity exceeded tolerance ({max_diff} > {tol})"


def test_t4_dual_worker_subprocess_campaign_and_audit() -> None:
    specs_full = build_lpt_job_specs("full")
    assert len(specs_full) == 8
    assert specs_full[0]["size_m"] == 50 and specs_full[0]["recipe"] == "integrated"
    assert len(build_lpt_job_specs("full", job_filter="seed2003")) == 4
    assert len(build_lpt_job_specs("full", job_filter="50m")) == 4

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        data_dir = root / "data"
        prepare_corpus(mode="smoke", out_dir=data_dir, vocab_size=384)
        out_dir = root / "camp"
        summary = run_t4_campaign(
            mode="smoke",
            data_root=data_dir,
            out_root=out_dir,
            cycles_override=1,
            workers=2,
            source_commit="test-t4",
            run_gauntlet_checks=True,
        )
        assert summary["accelerator_backend"] == "cuda_t4x2"
        assert summary["cuda_backend_verified"] is True
        assert summary["pending_queue"] == []
        assert summary["failed_jobs"] == {}
        assert len(summary["jobs"]) == 2
        assert summary["stage2"]["has_adapter_error"] is False, summary["stage2"]

        for key in ("results_zip", "models_zip", "resume_zip"):
            zp = Path(summary["archives"][key])
            assert zp.is_file() and zp.stat().st_size > 0
        for key in ("results_zip", "models_zip"):
            aud = audit_archive(summary["archives"][key])
            assert aud["passed"] is True, aud
            assert aud["accelerator_backend"] == "cuda_t4x2"


def test_t4_notebook_build_and_size() -> None:
    with tempfile.TemporaryDirectory() as td:
        out_nb = Path(td) / "XAVIER23_T4X2_OFFLINE.ipynb"
        info = build_notebook(source_commit="test-t4", out_path=out_nb)
        assert info["bytes"] < 900_000, info
        nb = json.loads(out_nb.read_text(encoding="utf-8"))
        assert nb["metadata"]["xavier23_accelerator"] == "cuda_t4x2"
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
