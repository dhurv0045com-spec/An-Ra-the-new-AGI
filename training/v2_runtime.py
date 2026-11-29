from __future__ import annotations

import json
import logging
import math
import shutil
import time
from pathlib import Path

import torch

from anra.anra_paths import (
    DRIVE_DIR,
    DRIVE_V2_CHECKPOINTS,
    OUTPUT_V2_DIR,
    ROOT,
    V2_BRAIN_CHECKPOINT,
    V2_IDENTITY_CHECKPOINT,
    V2_OUROBOROS_CHECKPOINT,
    V3_TOKENIZER_FILE,
    ensure_dirs,
    get_dataset_file,
    get_identity_file,
    get_teacher_files,
    get_v2_checkpoint,
)
from anra_brain import CausalTransformerV2
from tokenizer.subword_tokenizer import SubwordTokenizer
from tokenizer.tokenizer_adapter import TokenizerAdapter
from training.v2_config import (
    EXPECTED_PAD_TOKEN_ID,
    EXPECTED_SPECIAL_TOKENS,
    EXPECTED_TOKENIZER_VOCAB_SIZE,
    V2_MODEL,
    V2_REPORT_FILES,
)
from runtime.drive_session_manager import DriveSessionManager
from runtime.safe_load import safe_torch_load


ensure_dirs()
logger = logging.getLogger(__name__)

DRIVE_SESSION_MANAGER = DriveSessionManager(DRIVE_DIR)


def canonical_v2_checkpoint(kind: str = "brain") -> Path:
    mapping = {
        "brain": V2_BRAIN_CHECKPOINT,
        "identity": V2_IDENTITY_CHECKPOINT,
        "ouroboros": V2_OUROBOROS_CHECKPOINT,
    }
    return mapping.get(kind, V2_BRAIN_CHECKPOINT)


def v2_output_file(name: str) -> Path:
    OUTPUT_V2_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_V2_DIR / name


def v2_report_path(key: str) -> Path:
    filename = V2_REPORT_FILES.get(key, key)
    return v2_output_file(filename)


def atomic_save(payload: dict, output_path: Path, *, drive_dir: Path | None = DRIVE_V2_CHECKPOINTS) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(output_path)
    if drive_dir is not None:
        try:
            drive_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(output_path, drive_dir / output_path.name)
        except Exception as exc:
            logger.warning("Drive checkpoint mirror failed for %s: %s", output_path, exc)


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _read_step(path: Path) -> int:
    """Safely read step number from checkpoint without loading full model."""
    try:
        ckpt = safe_torch_load(path, map_location="cpu")
        return int(ckpt.get("step", ckpt.get("global_step", 0)))
    except Exception as exc:
        logger.warning("Could not read checkpoint step from %s: %s", path, exc)
        return 0


def _drive_artifact_path(name: str) -> Path:
    drive_filenames = {
        "brain": "anra_v2_brain.pt",
        "identity": "anra_v2_identity.pt",
        "ouroboros": "anra_v2_ouroboros.pt",
        "tokenizer": "tokenizer_v3.json",
        "eval_summary": "anra_v2_eval_summary.json",
    }
    return DRIVE_DIR / drive_filenames.get(name, f"anra_v2_{name}.pt")


def _local_artifact_path(name: str) -> Path:
    local_map = {
        "brain": V2_BRAIN_CHECKPOINT,
        "identity": V2_IDENTITY_CHECKPOINT,
        "ouroboros": V2_OUROBOROS_CHECKPOINT,
        "tokenizer": V3_TOKENIZER_FILE,
        "eval_summary": v2_report_path("eval_summary"),
    }
    return local_map.get(name, ROOT / f"anra_v2_{name}.pt")


def _drive_restore_candidates(name: str) -> list[Path]:
    canonical = _drive_artifact_path(name)
    candidates = [
        DRIVE_V2_CHECKPOINTS / canonical.name,
        canonical,
    ]
    if name == "tokenizer":
        # Older sessions may keep the canonical tokenizer in legacy checkpoint folders.
        candidates.extend(
            [
                DRIVE_V2_CHECKPOINTS / "tokenizer_v3.json",
                DRIVE_DIR / "tokenizer_v3.json",
            ]
        )
    return candidates


def restore_v2_artifact(name: str = "brain") -> bool:
    """
    Check Drive for checkpoint. If found, copy to local output dir.
    Returns True if restored, False if starting fresh.
    """
    local_path = _local_artifact_path(name)
    local_path.parent.mkdir(parents=True, exist_ok=True)

    source = None
    for candidate in _drive_restore_candidates(name):
        if candidate.exists():
            source = candidate
            break

    if source is None:
        print(f"[Restore] {name}: not on Drive — will start fresh")
        return False

    if local_path.exists() and local_path.stat().st_mtime >= source.stat().st_mtime:
        step = _read_step(local_path) if local_path.suffix == ".pt" else 0
        print(f"[Restore] {name}: already current (step={step})")
        return True

    try:
        shutil.copy2(source, local_path)
    except Exception as exc:
        logger.warning("Drive restore failed for %s from %s: %s", local_path, source, exc)
        return False

    step = _read_step(local_path) if local_path.suffix == ".pt" else 0
    print(f"[Restore] {name}: restored from Drive (step={step})")
    return True


def sync_to_drive(name: str = "brain") -> bool:
    """
    Copy local checkpoint to Drive. Always overwrites same file.
    Never creates new files. Returns True on success.
    """
    local_path = _local_artifact_path(name)
    if not local_path.exists():
        print(f"[Drive] {name}: local file not found, skipping")
        return False

    DRIVE_V2_CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    drive_root = _drive_artifact_path(name)
    drive_target = DRIVE_V2_CHECKPOINTS / drive_root.name

    try:
        drive_root.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_path, drive_target)
        shutil.copy2(local_path, drive_root)
        step = _read_step(local_path) if local_path.suffix == ".pt" else 0
        size_kb = local_path.stat().st_size // 1024
        print(f"[Drive] {name}: saved (step={step}, {size_kb}KB)")
        return True
    except Exception as e:
        print(f"[Drive] {name}: save failed ({e})")
        return False


def sync_v2_artifacts(
    checkpoint_path: Path,
    *,
    tokenizer_path: Path | None = None,
    extra_paths: list[Path] | None = None,
) -> None:
    del checkpoint_path, tokenizer_path
    sync_to_drive("brain")
    sync_to_drive("tokenizer")
    for extra in extra_paths or []:
        if extra.name == "v2_eval_summary.json":
            target = get_v2_checkpoint("brain").parent / "anra_v2_eval_summary.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(extra, target)
            sync_to_drive("eval_summary")


def _collect_tokenizer_texts(dataset_path: Path) -> list[str]:
    texts = [dataset_path.read_text(encoding="utf-8", errors="replace")]
    identity_path = get_identity_file()
    if identity_path is not None and identity_path.exists():
        texts.append(identity_path.read_text(encoding="utf-8", errors="replace"))
    for teacher_path in get_teacher_files():
        lines = teacher_path.read_text(encoding="utf-8", errors="replace").splitlines()
        texts.extend(line for line in lines if line.strip())
    return texts


def load_or_build_v2_tokenizer(
    *,
    dataset_path: Path | None = None,
    vocab_size: int = EXPECTED_TOKENIZER_VOCAB_SIZE,
) -> SubwordTokenizer:
    dataset_path = dataset_path or get_dataset_file()
    local = V3_TOKENIZER_FILE
    if local.exists():
        tokenizer = SubwordTokenizer.load(local)
        assert_tokenizer_contract(local, tokenizer)
        return tokenizer
    restored = restore_v2_artifact("tokenizer")
    if restored and local.exists():
        tokenizer = SubwordTokenizer.load(local)
        assert_tokenizer_contract(local, tokenizer)
        return tokenizer

    texts = _collect_tokenizer_texts(dataset_path)
    print(f"[build_brain] Building tokenizer_v3 from {dataset_path} ...", flush=True)
    tokenizer = SubwordTokenizer.train_from_texts(texts, vocab_size=vocab_size)
    tokenizer.save(local)
    assert_tokenizer_contract(local, tokenizer)
    try:
        drive_tok = DRIVE_DIR / "v2" / local.name
        drive_tok.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, drive_tok)
    except Exception as exc:
        logger.warning("Drive tokenizer mirror failed for %s: %s", local, exc)
    print(
        f"[build_brain] tokenizer_v3 built + mirrored to Drive. vocab_size={tokenizer.vocab_size}",
        flush=True,
    )
    return tokenizer


def assert_tokenizer_contract(path: Path, tokenizer: SubwordTokenizer) -> None:
    meta_path = path.with_suffix(path.suffix + ".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    vocab_size = int(meta.get("vocab_size", tokenizer.vocab_size))
    special_tokens = list(meta.get("special_tokens", tokenizer.special_tokens))
    if vocab_size != EXPECTED_TOKENIZER_VOCAB_SIZE:
        raise AssertionError(
            f"Tokenizer contract mismatch: vocab_size={vocab_size}, expected={EXPECTED_TOKENIZER_VOCAB_SIZE} "
            f"(meta={meta_path})"
        )
    if special_tokens != EXPECTED_SPECIAL_TOKENS:
        raise AssertionError(
            f"Tokenizer contract mismatch: special_tokens={special_tokens}, expected={EXPECTED_SPECIAL_TOKENS} "
            f"(meta={meta_path})"
        )
    if tokenizer.vocab_size != EXPECTED_TOKENIZER_VOCAB_SIZE:
        raise AssertionError(
            f"Tokenizer contract mismatch: tokenizer.vocab_size={tokenizer.vocab_size}, "
            f"expected={EXPECTED_TOKENIZER_VOCAB_SIZE} ({path})"
        )
    if tokenizer.pad_token_id != EXPECTED_PAD_TOKEN_ID:
        raise AssertionError(
            f"Tokenizer contract mismatch: pad_token_id={tokenizer.pad_token_id}, "
            f"expected={EXPECTED_PAD_TOKEN_ID} ({path})"
        )


def assert_model_tokenizer_contract(model: CausalTransformerV2, tokenizer: SubwordTokenizer) -> None:
    """Ensure model embeddings and tokenizer IDs share the same training contract."""
    if tokenizer.vocab_size != model.vocab_size:
        raise AssertionError(
            f"Tokenizer/model vocab mismatch: tokenizer.vocab_size={tokenizer.vocab_size}, "
            f"model.vocab_size={model.vocab_size}"
        )
    if tokenizer.pad_token_id != model.pad_token_id:
        raise AssertionError(
            f"Tokenizer/model pad mismatch: tokenizer.pad_token_id={tokenizer.pad_token_id}, "
            f"model.pad_token_id={model.pad_token_id}"
        )


def _checkpoint_vocab_size(model_state: dict[str, torch.Tensor]) -> int | None:
    for key, weight in model_state.items():
        if (
            key.endswith("token_embedding_table.weight")
            or key.endswith("lm_head.weight")
        ) and isinstance(weight, torch.Tensor) and weight.ndim >= 2:
            return int(weight.shape[0])
    return None


def _adapt_state_vocab_rows(
    model_state: dict[str, torch.Tensor],
    target_state: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Copy old embedding rows into a larger tokenizer contract without breaking checkpoints."""
    adapted = dict(model_state)
    for key, old_weight in model_state.items():
        target_weight = target_state.get(key)
        if (
            isinstance(old_weight, torch.Tensor)
            and isinstance(target_weight, torch.Tensor)
            and old_weight.ndim >= 2
            and target_weight.ndim == old_weight.ndim
            and old_weight.shape[1:] == target_weight.shape[1:]
            and old_weight.shape[0] < target_weight.shape[0]
            and (
                key.endswith("token_embedding_table.weight")
                or key.endswith("lm_head.weight")
            )
        ):
            new_weight = target_weight.detach().clone()
            new_weight[: old_weight.shape[0]] = old_weight.to(device=new_weight.device, dtype=new_weight.dtype)
            adapted[key] = new_weight
    return adapted


def _load_state_with_base_fallback(
    model: CausalTransformerV2,
    model_state: dict[str, torch.Tensor],
    *,
    strict: bool,
) -> None:
    try:
        model.load_state_dict(_adapt_state_vocab_rows(model_state, model.state_dict()), strict=strict)
        return
    except RuntimeError as exc:
        base = getattr(model, "model", None)
        if base is None:
            raise exc
        base.load_state_dict(_adapt_state_vocab_rows(model_state, base.state_dict()), strict=strict)


def build_v2_model(
    *,
    vocab_size: int,
    block_size: int = V2_MODEL.block_size,
    use_hexcore: bool = V2_MODEL.use_hexcore,
    hexcore_layers: tuple = V2_MODEL.hexcore_layers,
    hexcore_state_dim: int = V2_MODEL.hexcore_state_dim,
    hexcore_num_ops: int = V2_MODEL.hexcore_num_ops,
) -> CausalTransformerV2:
    if vocab_size not in {V2_MODEL.vocab_size, EXPECTED_TOKENIZER_VOCAB_SIZE}:
        raise AssertionError(
            f"Model/tokenizer vocab mismatch at construction: vocab_size={vocab_size}, "
            f"expected one of {{{V2_MODEL.vocab_size}, {EXPECTED_TOKENIZER_VOCAB_SIZE}}}"
        )
    return CausalTransformerV2(
        vocab_size=vocab_size,
        n_embd=V2_MODEL.n_embd,
        n_head=V2_MODEL.n_head,
        n_kv_head=V2_MODEL.n_kv_head,
        n_layer=V2_MODEL.n_layer,
        block_size=block_size,
        rms_norm_eps=V2_MODEL.rms_norm_eps,
        dropout=V2_MODEL.dropout,
        mod_layers=set(V2_MODEL.mod_layers),
        base_seq_len=V2_MODEL.base_seq_len,
        target_seq_len=V2_MODEL.target_seq_len,
        pad_token_id=V2_MODEL.pad_token_id,
        use_hexcore=use_hexcore,
        hexcore_layers=hexcore_layers,
        hexcore_state_dim=hexcore_state_dim,
        hexcore_num_ops=hexcore_num_ops,
    )


def build_frontier_model(
    *,
    hal_module=None,
) -> CausalTransformerV2:
    """
    Build the 1B frontier model from V2_1B_FRONTIER config.
    KV cache is disabled for training. HAL may be None.
    """
    from training.v2_config import (
        CANONICAL_VOCAB_SIZE,
        EXPECTED_TOKENIZER_VOCAB_SIZE,
        V2_1B_FRONTIER as cfg,
    )

    if cfg.vocab_size not in {EXPECTED_TOKENIZER_VOCAB_SIZE, CANONICAL_VOCAB_SIZE}:
        raise AssertionError(
            f"1B vocab mismatch: config={cfg.vocab_size} "
            f"tokenizer={EXPECTED_TOKENIZER_VOCAB_SIZE}"
        )

    if hal_module is None and cfg.use_hal:
        try:
            from anra.anra_paths import DRIVE_LOGS, HAL_STATE_FILE
            from identity.hal import HALModule

            _hal_drive_path = DRIVE_LOGS / "hal_state.json"
            _hal_path = _hal_drive_path if _hal_drive_path.exists() else HAL_STATE_FILE
            if _hal_path.exists():
                hal_module = HALModule.load(str(_hal_path))
                print(f"[build_frontier_model] HAL loaded from {_hal_path}")
            else:
                hal_module = HALModule()
                print("[build_frontier_model] HAL initialized fresh")
        except Exception as exc:
            print(f"[build_frontier_model] HAL init failed: {exc}; continuing without HAL")
            hal_module = None

    model = CausalTransformerV2(
        vocab_size=cfg.vocab_size,
        n_embd=cfg.n_embd,
        n_head=cfg.n_head,
        n_kv_head=cfg.n_kv_head,
        n_layer=cfg.n_layer,
        block_size=cfg.block_size,
        rms_norm_eps=cfg.rms_norm_eps,
        dropout=cfg.dropout,
        mod_layers=set(cfg.mod_layers),
        base_seq_len=cfg.base_seq_len,
        target_seq_len=cfg.target_seq_len,
        pad_token_id=cfg.pad_token_id,
        use_layer_temperature_bias=True,
        use_hal=cfg.use_hal,
        hal_module=hal_module,
    )

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        print("  [build_frontier_model] Gradient checkpointing: ENABLED")
    else:
        setattr(model, "gradient_checkpointing", True)
        print("  [build_frontier_model] Gradient checkpointing flag: ENABLED")

    if hasattr(model, "disable_kv_cache"):
        model.disable_kv_cache()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"[build_frontier_model] Built {total_params / 1e6:.0f}M param model")
    print(
        f"  n_embd={cfg.n_embd}  n_layer={cfg.n_layer}  "
        f"n_head={cfg.n_head}  n_kv_head={cfg.n_kv_head}"
    )
    print(f"  block_size={cfg.block_size}  vocab={cfg.vocab_size}")
    print(f"  HAL: {'enabled' if cfg.use_hal else 'disabled'}")
    return model


def load_checkpoint(
    model: CausalTransformerV2,
    optimizer: torch.optim.Optimizer | None,
    scheduler,
    mp_trainer,
    checkpoint_path: Path,
    *,
    device: torch.device,
    strict: bool = False,
) -> dict[str, float | int | bool | str]:
    state = {
        "loaded": False,
        "global_step": 0,
        "epoch": 0,
        "best_loss": float("inf"),
    }
    ckpt = checkpoint_path
    if not ckpt.exists():
        kind = "brain"
        if "identity" in ckpt.name:
            kind = "identity"
        elif "ouroboros" in ckpt.name:
            kind = "ouroboros"
        restored = restore_v2_artifact(kind)
        if restored:
            ckpt = get_v2_checkpoint(kind)
    if not ckpt.exists():
        return state

    blob = safe_torch_load(ckpt, map_location=device)
    model_state = blob.get("model_state_dict", blob.get("model", blob)) if isinstance(blob, dict) else blob
    if isinstance(model_state, dict):
        ckpt_vocab_size = _checkpoint_vocab_size(model_state)
        if ckpt_vocab_size is not None and ckpt_vocab_size > model.vocab_size:
            raise AssertionError(
                f"Checkpoint/model vocab mismatch: checkpoint vocab_size={ckpt_vocab_size}, "
                f"model.vocab_size={model.vocab_size} ({ckpt})"
            )
    if isinstance(blob, dict):
        ckpt_config = blob.get("model_config", {})
        if isinstance(ckpt_config, dict):
            ckpt_pad = ckpt_config.get("pad_token_id")
            if ckpt_pad is not None and int(ckpt_pad) != model.pad_token_id:
                raise AssertionError(
                    f"Checkpoint/model pad mismatch: checkpoint pad_token_id={ckpt_pad}, "
                    f"model.pad_token_id={model.pad_token_id} ({ckpt})"
                )
    try:
        _load_state_with_base_fallback(model, model_state, strict=strict)
    except RuntimeError:
        print("[v2_runtime] Architecture changed — starting fresh (old checkpoint incompatible)")
        return state
    if isinstance(blob, dict):
        if optimizer is not None:
            try:
                optimizer.load_state_dict(blob.get("optimizer_state_dict", blob.get("optimizer", {})))
            except Exception as exc:
                logger.warning("Optimizer state restore failed from %s: %s", ckpt, exc)
        if scheduler is not None:
            try:
                scheduler.load_state_dict(blob.get("scheduler_state_dict", blob.get("scheduler", {})))
            except Exception as exc:
                logger.warning("Scheduler state restore failed from %s: %s", ckpt, exc)
        if mp_trainer is not None:
            try:
                scaler_state = blob.get("scaler_state_dict", blob.get("scaler"))
                if scaler_state:
                    mp_trainer.load_state_dict(scaler_state)
            except Exception as exc:
                logger.warning("Mixed-precision scaler restore failed from %s: %s", ckpt, exc)
        state["global_step"] = int(blob.get("global_step", blob.get("step", 0)))
        state["epoch"] = int(blob.get("epoch", 0))
        state["best_loss"] = float(blob.get("best_loss", float("inf")))
    state["loaded"] = True
    return state


@torch.no_grad()
def generate_text(
    model: CausalTransformerV2,
    tokenizer: TokenizerAdapter,
    prompt: str,
    *,
    device: torch.device,
    max_new_tokens: int = 96,
    temperature: float = 0.9,
    top_k: int = 40,
) -> str:
    model.eval()
    special = tokenizer.special_ids()
    ids = [special["<bos>"]] + tokenizer.encode(prompt)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    for _ in range(max_new_tokens):
        x_cond = x[:, -model.block_size :]
        logits, _ = model(x_cond)
        next_logits = logits[:, -1, :] / max(temperature, 1e-4)
        if top_k > 0:
            values, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
            next_logits = next_logits.masked_fill(next_logits < values[:, [-1]], float("-inf"))
        probs = torch.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        x = torch.cat([x, next_token], dim=1)
        if int(next_token.item()) == special["<eos>"]:
            break
    prompt_token_count = 1 + len(tokenizer.encode(prompt))
    answer_ids = x[0].tolist()[prompt_token_count:]
    return tokenizer.decode(answer_ids).strip()


def model_summary(model: torch.nn.Module) -> dict[str, int]:
    return {
        "parameters": sum(param.numel() for param in model.parameters()),
        "trainable_parameters": sum(param.numel() for param in model.parameters() if param.requires_grad),
    }


def load_session_state() -> dict[str, object]:
    path = v2_report_path("session_state")
    if not path.exists():
        return {"successful_sessions": 0, "eval_scores": []}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Session state read failed from %s: %s", path, exc)
        return {"successful_sessions": 0, "eval_scores": []}


def update_session_state(*, eval_score: float | None = None) -> dict[str, object]:
    state = load_session_state()
    state["successful_sessions"] = int(state.get("successful_sessions", 0)) + 1
    scores = list(state.get("eval_scores", []))
    if eval_score is not None and not math.isnan(eval_score):
        scores.append({"score": float(eval_score), "ts": time.time()})
    state["eval_scores"] = scores[-12:]
    write_json(v2_report_path("session_state"), state)
    return state
