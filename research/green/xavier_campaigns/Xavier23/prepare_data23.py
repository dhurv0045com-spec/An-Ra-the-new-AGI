"""Offline real-corpus preparer & exact static-shape cross-doc packer for Xavier 23."""

from __future__ import annotations

import argparse
import bz2
import gzip
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tokenizer23 import (
    DEFAULT_VOCAB_SIZE,
    DOC_ID,
    EOS_ID,
    PAD_ID,
    Xavier23Tokenizer,
    tokenizer_diagnostics,
    train_shared_tokenizer,
)

MANIFEST_SCHEMA = "xavier23-data-manifest-v1"
TARGETS_PER_WINDOW = 128
# Physical input bucket length holds 128 valid loss-bearing next-token targets + up to 16
# boundary/document/EOS positions so every packed window ALWAYS carries >= 128 valid targets!
PHYSICAL_BUCKET_LEN = 144

VERIFIED_CORPORA: dict[str, dict[str, str]] = {
    "dolly15k": {
        "dataset_id": "databricks/databricks-dolly-15k",
        "revision": "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
        "license": "CC-BY-SA-3.0",
        "url": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
        "filename": "databricks-dolly-15k.jsonl",
        "provenance": "human_authored_instruction_qa",
    },
    "oasst1": {
        "dataset_id": "OpenAssistant/oasst1",
        "revision": "fdf72ae0827c1cda404aff25b6603abec9e3399b",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/fdf72ae0827c1cda404aff25b6603abec9e3399b/2023-04-12_oasst_ready.trees.jsonl.gz",
        "filename": "2023-04-12_oasst_ready.trees.jsonl.gz",
        "provenance": "human_authored_conversation_trees",
    },
    "simplewiki": {
        "dataset_id": "wikimedia/simplewiki",
        "revision": "latest-2026-12-02",
        "license": "CC-BY-SA-4.0",
        "url": "https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2",
        "filename": "simplewiki-latest-pages-articles.xml.bz2",
        "provenance": "human_authored_encyclopedic_prose",
    },
}

USER_AGENT = "AnRaXavier23Research/1.0 (https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI)"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_for_dedup(text: str) -> str:
    s = re.sub(r"\s+", " ", text.lower()).strip()
    return re.sub(r"[^a-z0-9 ]+", "", s)


def _shingle_signature(norm_text: str, k: int = 5) -> str:
    words = norm_text.split()
    if len(words) < k:
        return hashlib.sha256(norm_text.encode("utf-8")).hexdigest()[:16]
    shingles = {" ".join(words[i : i + k]) for i in range(0, min(len(words) - k + 1, 64))}
    top = sorted(shingles)[:8]
    return hashlib.sha256("|".join(top).encode("utf-8")).hexdigest()[:16]


def _assign_split(source_family: str, doc_id: str) -> str:
    """Deterministic split by (source_family, doc_id/thread_id) BEFORE windowing or augmentation."""
    h = int(hashlib.sha256(f"{source_family}::{doc_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 86:
        return "train"
    if h < 91:
        return "val"
    if h < 96:
        return "test"
    return "sealed_confirm"


def _strip_wikitext(raw: str) -> str:
    s = re.sub(r"\{\{[^{}]*\}\}", " ", raw)
    s = re.sub(r"\{\{[^{}]*\}\}", " ", s)
    s = re.sub(r"\[\[(?:File|Image|Category):[^\]]*\]\]", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"<ref[^>]*>.*?</ref>", " ", s, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"'{2,}", "", s)
    s = re.sub(r"={2,}\s*([^=]+?)\s*={2,}", r"\n\1.\n", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def download_file(url: str, dest: Path) -> Path:
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1024:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, headers={"User-Agent": USER_AGENT}, stream=True, timeout=60) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    return dest


def iter_dolly_records(path: Path) -> Iterable[dict[str, Any]]:
    offset = 0
    with path.open("rb") as f:
        for idx, raw_line in enumerate(f):
            b_start = offset
            offset += len(raw_line)
            if not raw_line.strip():
                continue
            row = json.loads(raw_line.decode("utf-8"))
            inst = str(row.get("instruction", "")).strip()
            ctx = str(row.get("context", "")).strip()
            resp = str(row.get("response", "")).strip()
            cat = str(row.get("category", "general")).strip()
            if not inst or not resp:
                continue
            text = f"<SYS>task:{cat}\n<USR>{inst}"
            if ctx:
                text += f"\nContext: {ctx}"
            text += f"\n<AST>{resp}"
            yield {
                "source_family": "dolly15k",
                "doc_id": f"dolly_{idx}",
                "text": text,
                "byte_start": b_start,
                "byte_end": offset,
                "domain": f"dolly_{cat}",
                "license": VERIFIED_CORPORA["dolly15k"]["license"],
            }


def _flatten_oasst_tree(node: Mapping[str, Any], prefix: list[str], out: list[str]) -> None:
    role = str(node.get("role", ""))
    txt = str(node.get("text", "")).strip()
    if not txt or node.get("deleted") or node.get("review_result") is False:
        return
    tag = "<USR>" if role == "prompter" else "<AST>"
    cur = [*prefix, f"{tag}{txt}"]
    replies = [r for r in (node.get("replies") or []) if isinstance(r, Mapping)]
    if not replies:
        if len(cur) >= 2:
            out.append("\n".join(cur))
        return
    for r in replies[:2]:  # cap branching per thread to avoid near-duplicate explosions
        _flatten_oasst_tree(r, cur, out)


def iter_oasst1_records(path: Path, *, max_trees: int = 12000) -> Iterable[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= max_trees:
                break
            if not line.strip():
                continue
            tree = json.loads(line)
            prompt = tree.get("prompt") or {}
            lang = str(prompt.get("lang", ""))
            if lang not in ("en", "es", "fr", "de", "hi", ""):
                continue
            convs: list[str] = []
            _flatten_oasst_tree(prompt, [], convs)
            if not convs:
                continue
            tid = str(tree.get("message_tree_id", f"tree_{idx}"))
            # Keep single best path per tree (avoid cross-branch leakage)
            best = max(convs, key=len)
            yield {
                "source_family": "oasst1",
                "doc_id": f"oasst_{tid}",
                "text": best,
                "byte_start": idx,
                "byte_end": idx + len(best.encode("utf-8")),
                "domain": f"oasst_{lang or 'unk'}",
                "license": VERIFIED_CORPORA["oasst1"]["license"],
            }


def iter_simplewiki_records(path: Path, *, max_articles: int = 15000) -> Iterable[dict[str, Any]]:
    count = 0
    with bz2.open(path, "rb") as f:
        context = ET.iterparse(f, events=("end",))
        for _event, elem in context:
            if not elem.tag.endswith("page"):
                continue
            ns = elem.findtext("./{*}ns", default="0")
            title = elem.findtext("./{*}title", default="").strip()
            pid = elem.findtext("./{*}id", default="").strip()
            text = elem.findtext("./{*}revision/{*}text", default="")
            elem.clear()
            if ns != "0" or not title or not text or text.lstrip().lower().startswith("#redirect"):
                continue
            clean = _strip_wikitext(text)
            if len(clean) < 200:
                continue
            doc_text = f"<SYS>encyclopedia:{title}\n{clean}"
            yield {
                "source_family": "simplewiki",
                "doc_id": f"wiki_{pid}",
                "text": doc_text,
                "byte_start": 0,
                "byte_end": len(doc_text.encode("utf-8")),
                "domain": "simplewiki_en",
                "license": VERIFIED_CORPORA["simplewiki"]["license"],
            }
            count += 1
            if count >= max_articles:
                break


def _make_smoke_records() -> list[dict[str, Any]]:
    """Explicitly labeled synthetic fixture ONLY for offline `--mode smoke` tests (never full mode)."""
    topics = [
        ("gravity", "Objects with mass attract each other proportional to their mass and inversely to squared distance."),
        ("photosynthesis", "Plants convert sunlight, water, and carbon dioxide into glucose and oxygen in chloroplasts."),
        ("sorting", "Merge sort divides a sequence recursively in half and merges sorted halves in O(n log n) time."),
        ("causality", "Observational correlation can arise from hidden confounders; controlled interventions identify causal effects."),
        ("calibration", "A calibrated model assigns lower confidence when evidence is noisy or out of distribution."),
        ("memory", "Associative memory retrieves stored values by key matching while recency decay overwrites stale entries."),
    ]
    rows: list[dict[str, Any]] = []
    for i in range(64):
        tname, desc = topics[i % len(topics)]
        txt = (
            f"<SYS>synthetic_smoke_fixture:{tname}_{i}\n"
            f"<USR>Explain {tname} variant {i} and give a concise check.\n"
            f"<AST>{desc} In example {i}, compare state {i % 7} with state {(i + 3) % 7} and verify invariants."
        )
        rows.append({
            "source_family": "synthetic_smoke_only",
            "doc_id": f"smoke_{i}",
            "text": txt,
            "byte_start": 0,
            "byte_end": len(txt.encode("utf-8")),
            "domain": f"smoke_{tname}",
            "license": "synthetic_fixture",
        })
    return rows


def _benchmark_overlap_fingerprints() -> set[str]:
    """Build normalized fingerprints of public X22/GAUNTLET prompts to reject benchmark overlap."""
    fps: set[str] = set()
    try:
        from gauntlet.v4.tasks import build_all_v4_benchmark_tasks

        tasks = build_all_v4_benchmark_tasks()
        for items in tasks.values() if isinstance(tasks, Mapping) else []:
            for c in items if isinstance(items, Sequence) else []:
                txt = getattr(c, "question", "") or str(getattr(c, "facts", ""))
                if txt and len(txt) >= 12:
                    fps.add(_normalize_for_dedup(txt))
    except Exception:
        pass
    return fps


def deduplicate_and_split(
    records: Iterable[dict[str, Any]],
    *,
    overlap_fps: set[str] | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    """Split by (source_family, doc_id) BEFORE windowing with exact + near-dedup + overlap screening."""
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": [], "sealed_confirm": []}
    seen_exact: set[str] = set()
    seen_near: set[str] = set()
    ov_fps = overlap_fps or set()
    stats = {
        "input_records": 0,
        "dropped_exact_dup": 0,
        "dropped_near_dup": 0,
        "dropped_benchmark_overlap": 0,
        "dropped_too_short": 0,
        "kept_records": 0,
    }
    for rec in records:
        stats["input_records"] += 1
        txt = str(rec["text"]).strip()
        if len(txt) < 32:
            stats["dropped_too_short"] += 1
            continue
        norm = _normalize_for_dedup(txt)
        ex_h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if ex_h in seen_exact:
            stats["dropped_exact_dup"] += 1
            continue
        sig = _shingle_signature(norm, k=5)
        if sig in seen_near:
            stats["dropped_near_dup"] += 1
            continue
        if ov_fps and norm in ov_fps:
            stats["dropped_benchmark_overlap"] += 1
            continue
        seen_exact.add(ex_h)
        seen_near.add(sig)
        sp = _assign_split(str(rec["source_family"]), str(rec["doc_id"]))
        splits[sp].append(rec)
        stats["kept_records"] += 1
    return splits, stats


def pack_split_exact_windows(
    records: Sequence[dict[str, Any]],
    tok: Xavier23Tokenizer,
    *,
    targets_per_window: int = TARGETS_PER_WINDOW,
    bucket_len: int = PHYSICAL_BUCKET_LEN,
    source_to_id: dict[str, int] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Pack across documents into static-shape windows carrying EXACTLY `targets_per_window` valid targets.

    Surplus tokens carry forward into the next window with zero padding or target duplication counted.
    Document IDs increment per record so attention & SSM strictly reset across document boundaries.
    """
    if bucket_len < targets_per_window + 2:
        raise ValueError("bucket_len must be >= targets_per_window + 2")

    src_map = source_to_id if source_to_id is not None else {}
    inp_rows: list[list[int]] = []
    lbl_rows: list[list[int]] = []
    msk_rows: list[list[int]] = []
    doc_rows: list[list[int]] = []
    sid_rows: list[int] = []
    sample_rows: list[int] = []

    buf_toks: list[int] = []
    buf_docs: list[int] = []
    buf_src: list[int] = []
    next_doc = 1
    total_raw_bytes = 0
    total_encoded_toks = 0
    src_counts: Counter[str] = Counter()
    src_tok_counts: Counter[str] = Counter()
    answer_present = 0

    def _emit_from_buffer() -> bool:
        nonlocal buf_toks, buf_docs, buf_src
        # Need at least targets_per_window + 1 tokens to score targets_per_window next-token pairs
        if len(buf_toks) < targets_per_window + 1:
            return False
        take = targets_per_window + 1
        x = buf_toks[:take]
        d = buf_docs[:take]
        s_tag = buf_src[0]
        # Shift causal labels: predict x[t+1] from x[t]; mask cross-doc boundary transitions!
        # Since we want EXACTLY targets_per_window valid scored targets, keep sliding in buffer
        # when boundary crosses docs until we collect `targets_per_window` valid pairs (<= bucket_len).
        inp: list[int] = []
        lbl: list[int] = []
        msk: list[int] = []
        doc: list[int] = []
        valid = 0
        idx = 0
        while idx < len(buf_toks) - 1 and len(inp) < bucket_len and valid < targets_per_window:
            same_doc = (buf_docs[idx] == buf_docs[idx + 1])
            inp.append(buf_toks[idx])
            lbl.append(buf_toks[idx + 1] if same_doc else PAD_ID)
            msk.append(1 if same_doc else 0)
            doc.append(buf_docs[idx])
            if same_doc:
                valid += 1
            idx += 1
        if valid < targets_per_window:
            return False
        # Pad remaining tail inside physical bucket with PAD_ID & mask=0 (never counted as target!)
        while len(inp) < bucket_len:
            inp.append(PAD_ID)
            lbl.append(PAD_ID)
            msk.append(0)
            doc.append(0)
        inp_rows.append(inp)
        lbl_rows.append(lbl)
        msk_rows.append(msk)
        doc_rows.append(doc)
        sid_rows.append(s_tag)
        sample_rows.append(len(sample_rows))
        # Carry surplus positions forward cleanly!
        buf_toks = buf_toks[idx:]
        buf_docs = buf_docs[idx:]
        buf_src = buf_src[idx:]
        return True

    for rec in records:
        sf = str(rec["source_family"])
        if sf not in src_map:
            src_map[sf] = len(src_map) + 1
        sid = src_map[sf]
        txt = str(rec["text"])
        if "<AST>" in txt:
            answer_present += 1
        total_raw_bytes += len(txt.encode("utf-8"))
        ids = [DOC_ID, *tok.encode(txt, add_bos=False, add_eos=False), EOS_ID]
        total_encoded_toks += len(ids)
        src_counts[sf] += 1
        src_tok_counts[sf] += len(ids)
        buf_toks.extend(ids)
        buf_docs.extend([next_doc] * len(ids))
        buf_src.extend([sid] * len(ids))
        next_doc += 1
        while _emit_from_buffer():
            pass

    n = len(inp_rows)
    arrays = {
        "input_ids": np.asarray(inp_rows, dtype=np.int32) if n else np.zeros((0, bucket_len), dtype=np.int32),
        "labels": np.asarray(lbl_rows, dtype=np.int32) if n else np.zeros((0, bucket_len), dtype=np.int32),
        "loss_mask": np.asarray(msk_rows, dtype=np.int8) if n else np.zeros((0, bucket_len), dtype=np.int8),
        "doc_ids": np.asarray(doc_rows, dtype=np.int32) if n else np.zeros((0, bucket_len), dtype=np.int32),
        "source_ids": np.asarray(sid_rows, dtype=np.int32) if n else np.zeros((0,), dtype=np.int32),
        "sample_ids": np.asarray(sample_rows, dtype=np.int64) if n else np.zeros((0,), dtype=np.int64),
    }
    valid_targets = int(arrays["loss_mask"].sum())
    stats = {
        "unique_records": len(records),
        "packed_windows": n,
        "bucket_len": bucket_len,
        "targets_per_window": targets_per_window,
        "valid_target_tokens": valid_targets,
        "surplus_carried_tail_tokens": len(buf_toks),
        "total_raw_utf8_bytes": total_raw_bytes,
        "total_encoded_tokens": total_encoded_toks,
        "source_record_counts": dict(src_counts),
        "source_token_counts": dict(src_tok_counts),
        "answer_tag_survival_rate": round(answer_present / max(1, len(records)), 4),
    }
    return arrays, stats


def compute_prefix_digest(
    input_ids: np.ndarray,
    labels: np.ndarray,
    loss_mask: np.ndarray,
    source_ids: np.ndarray,
    sample_ids: np.ndarray,
) -> str:
    """SHA-256 over ordered input, label, mask, source, and sample IDs (shared-prefix proof)."""
    h = hashlib.sha256()
    for arr in (input_ids, labels, loss_mask, source_ids, sample_ids):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def verify_shards_and_manifest(data_dir: str | Path, *, require_real_corpus: bool = False) -> dict[str, Any]:
    """Verify shard checksums, exact 128 targets/window invariant, and real-corpus provenance."""
    root = Path(data_dir)
    mp = root / "DATA_MANIFEST.json"
    if not mp.is_file():
        raise FileNotFoundError(
            f"MISSING_REAL_CORPUS_SHARDS: {mp} not found. Run:\n"
            "  python -B research/green/xavier_campaigns/Xavier23/prepare_data23.py --mode full --out <dir>\n"
            "Then attach <dir> as a Kaggle input dataset before Run All."
        )
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    if require_real_corpus and manifest.get("data_kind") != "real_human_corpus":
        raise ValueError(
            f"MISSING_REAL_CORPUS_SHARDS: full mode forbids data_kind={manifest.get('data_kind')!r}. "
            "Attach prepared real human-authored shards (dolly15k / oasst1 / simplewiki)."
        )
    tok_path = root / "tokenizer_artifact.json"
    tok = Xavier23Tokenizer.load(tok_path)
    if manifest.get("tokenizer_sha256") != tok.artifact_sha256:
        raise ValueError("MANIFEST_TOKENIZER_SHA_MISMATCH")

    checked: dict[str, Any] = {}
    for sp, info in manifest["splits"].items():
        sp_path = root / info["filename"]
        actual_sha = _sha256_file(sp_path)
        if actual_sha != info["sha256"]:
            raise ValueError(f"SHARD_SHA_MISMATCH: {sp_path.name}")
        data = np.load(sp_path)
        msk = data["loss_mask"]
        if msk.shape[0] > 0:
            per_row = msk.sum(axis=1)
            if not np.all(per_row == TARGETS_PER_WINDOW):
                raise ValueError(f"INVALID_TARGETS_PER_WINDOW in {sp}: min={per_row.min()} max={per_row.max()}")
        checked[sp] = {"windows": int(msk.shape[0]), "valid_targets": int(msk.sum()), "sha256_ok": True}
    return {"passed": True, "data_kind": manifest.get("data_kind"), "tokenizer_sha256": tok.artifact_sha256, "splits": checked}


def prepare_corpus(
    *,
    mode: str,
    out_dir: str | Path,
    raw_dir: str | Path | None = None,
    sources: Sequence[str] = ("dolly15k", "oasst1"),
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    max_oasst_trees: int = 12000,
    max_wiki_articles: int = 15000,
    download: bool = True,
) -> dict[str, Any]:
    """Prepare disjoint, deduplicated, BPE-tokenized, exact-128-target-packed shards + manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw_root = Path(raw_dir) if raw_dir else (out / "_raw_downloads")

    records: list[dict[str, Any]] = []
    used_sources: list[dict[str, Any]] = []
    if mode == "smoke":
        records = _make_smoke_records()
        used_sources.append({"source": "synthetic_smoke_only", "license": "synthetic_fixture", "note": "smoke_only_never_full"})
        data_kind = "synthetic_smoke_only"
    else:
        data_kind = "real_human_corpus"
        for src in sources:
            if src not in VERIFIED_CORPORA:
                raise ValueError(f"Unknown corpus {src!r}; valid={sorted(VERIFIED_CORPORA)}")
            meta = dict(VERIFIED_CORPORA[src])
            fpath = raw_root / meta["filename"]
            if download and not fpath.is_file():
                download_file(meta["url"], fpath)
            if not fpath.is_file():
                raise FileNotFoundError(f"MISSING_RAW_CORPUS: {fpath} (url={meta['url']})")
            meta["raw_sha256"] = _sha256_file(fpath)
            meta["raw_bytes"] = fpath.stat().st_size
            if src == "dolly15k":
                recs = list(iter_dolly_records(fpath))
            elif src == "oasst1":
                recs = list(iter_oasst1_records(fpath, max_trees=max_oasst_trees))
            else:
                recs = list(iter_simplewiki_records(fpath, max_articles=max_wiki_articles))
            meta["parsed_records"] = len(recs)
            used_sources.append(meta)
            records.extend(recs)

    overlap_fps = _benchmark_overlap_fingerprints()
    splits, dedup_stats = deduplicate_and_split(records, overlap_fps=overlap_fps)
    if not splits["train"]:
        raise RuntimeError("No training records survived deduplication & splitting")

    # Train shared tokenizer STRICTLY on training split only
    train_texts = [r["text"] for r in splits["train"]]
    tok = train_shared_tokenizer(
        train_texts,
        vocab_size=vocab_size,
        version="x23-bpe-v1",
        provenance_note=f"data_kind={data_kind};sources={[s.get('dataset_id', s.get('source')) for s in used_sources]}",
    )
    tok_path = out / "tokenizer_artifact.json"
    tok.save(tok_path)

    # Diagnostics on small sample per domain
    sample_by_dom: dict[str, list[str]] = {}
    for r in splits["val"][:200] + splits["train"][:200]:
        sample_by_dom.setdefault(str(r["domain"]), []).append(str(r["text"]))
    tok_diag = tokenizer_diagnostics(tok, sample_by_dom, max_seq_check=128)

    source_to_id: dict[str, int] = {}
    split_manifest: dict[str, Any] = {}
    for sp_name, sp_recs in splits.items():
        arrs, sp_stats = pack_split_exact_windows(sp_recs, tok, source_to_id=source_to_id)
        fname = f"shard_{sp_name}.npz"
        fpath = out / fname
        np.savez_compressed(fpath, **arrs)
        split_manifest[sp_name] = {
            "filename": fname,
            "sha256": _sha256_file(fpath),
            "bytes": fpath.stat().st_size,
            **sp_stats,
        }

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "data_kind": data_kind,
        "sources": used_sources,
        "source_id_map": source_to_id,
        "dedup_and_overlap": dedup_stats,
        "tokenizer_sha256": tok.artifact_sha256,
        "tokenizer_diagnostics": tok_diag,
        "targets_per_window": TARGETS_PER_WINDOW,
        "physical_bucket_len": PHYSICAL_BUCKET_LEN,
        "splits": split_manifest,
        "total_shard_bytes": sum(v["bytes"] for v in split_manifest.values()),
    }
    (out / "DATA_MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke", "full"), default="full")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, default=None)
    ap.add_argument("--sources", default="dolly15k,oasst1")
    ap.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE)
    ap.add_argument("--max-oasst-trees", type=int, default=12000)
    ap.add_argument("--max-wiki-articles", type=int, default=15000)
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    srcs = [s.strip() for s in args.sources.split(",") if s.strip()]
    m = prepare_corpus(
        mode=args.mode,
        out_dir=args.out,
        raw_dir=args.raw_dir,
        sources=srcs,
        vocab_size=args.vocab_size,
        max_oasst_trees=args.max_oasst_trees,
        max_wiki_articles=args.max_wiki_articles,
        download=not args.no_download,
    )
    print(json.dumps({
        "data_kind": m["data_kind"],
        "tokenizer_sha256": m["tokenizer_sha256"],
        "dedup": m["dedup_and_overlap"],
        "splits": {k: {"windows": v["packed_windows"], "valid_targets": v["valid_target_tokens"], "mb": round(v["bytes"] / 1e6, 2)} for k, v in m["splits"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
