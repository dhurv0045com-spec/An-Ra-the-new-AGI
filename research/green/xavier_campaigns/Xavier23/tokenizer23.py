"""Shared, versioned Byte-Level BPE tokenizer (MXU-aligned vocab=4096) for Xavier 23."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

TOKENIZER_SCHEMA = "xavier23-tokenizer-v1"
DEFAULT_VOCAB_SIZE = 4096  # 32 * 128 MXU-aligned

SPECIAL_TOKENS: tuple[str, ...] = (
    "<PAD>",
    "<BOS>",
    "<EOS>",
    "<DOC>",
    "<SYS>",
    "<USR>",
    "<AST>",
    "<EVID>",
    "<ACT>",
    "<ABSTAIN>",
    "<QUERY>",
    "<VERIFY>",
    "<SEP>",
    "<UNK>",
)

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
DOC_ID = 3
SYS_ID = 4
USR_ID = 5
AST_ID = 6
EVID_ID = 7
ACT_ID = 8
ABSTAIN_ID = 9
QUERY_ID = 10
VERIFY_ID = 11
SEP_ID = 12
UNK_ID = 13

# Offset after special tokens for pure byte-fallback IDs (0..255 -> 14..269)
BYTE_OFFSET = len(SPECIAL_TOKENS)
BYTE_BASE_VOCAB = BYTE_OFFSET + 256  # 270


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_B2U = _bytes_to_unicode()
_U2B = {v: k for k, v in _B2U.items()}


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class Xavier23Tokenizer:
    """Deterministic Byte-Level BPE tokenizer with pure-Python fallback & exact freeze hashing."""

    def __init__(self, artifact: Mapping[str, Any]) -> None:
        self.artifact = dict(artifact)
        self.version = str(artifact.get("version", "x23-bpe-v1"))
        self.vocab_size = int(artifact["vocab_size"])
        self.special_tokens: dict[str, int] = {str(k): int(v) for k, v in artifact["special_tokens"].items()}
        self.vocab: dict[str, int] = {str(k): int(v) for k, v in artifact["vocab"].items()}
        self.id_to_token: dict[int, str] = {int(v): str(k) for k, v in self.vocab.items()}
        self.merges: list[tuple[str, str]] = [
            (str(pair[0]), str(pair[1])) for pair in artifact.get("merges", [])
        ]
        self.merge_ranks: dict[tuple[str, str], int] = {m: i for i, m in enumerate(self.merges)}
        self.mode = str(artifact.get("mode", "bpe_byte_fallback"))
        self.provenance = dict(artifact.get("provenance", {}))
        self._hf_tok: Any = None
        if artifact.get("hf_tokenizer_json"):
            try:
                from tokenizers import Tokenizer  # type: ignore[import-not-found]

                self._hf_tok = Tokenizer.from_str(str(artifact["hf_tokenizer_json"]))
            except Exception:
                self._hf_tok = None

        core_payload = {
            "schema": TOKENIZER_SCHEMA,
            "version": self.version,
            "mode": self.mode,
            "vocab_size": self.vocab_size,
            "special_tokens": self.special_tokens,
            "vocab": self.vocab,
            "merges": [[a, b] for a, b in self.merges],
        }
        self.artifact_sha256 = _sha256_json(core_payload)

    @property
    def pad_id(self) -> int:
        return self.special_tokens["<PAD>"]

    @property
    def bos_id(self) -> int:
        return self.special_tokens["<BOS>"]

    @property
    def eos_id(self) -> int:
        return self.special_tokens["<EOS>"]

    @property
    def doc_id(self) -> int:
        return self.special_tokens["<DOC>"]

    def _byte_encode_chunk(self, text: str) -> list[int]:
        raw = text.encode("utf-8")
        if self.mode == "byte_baseline":
            return [BYTE_OFFSET + b for b in raw]
        symbols = [_B2U[b] for b in raw]
        while len(symbols) >= 2:
            best_rank: int | None = None
            best_pair: tuple[str, str] | None = None
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                r = self.merge_ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            merged: list[str] = []
            i = 0
            while i < len(symbols):
                if i + 1 < len(symbols) and symbols[i] == best_pair[0] and symbols[i + 1] == best_pair[1]:
                    merged.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        ids: list[int] = []
        for s in symbols:
            if s in self.vocab:
                ids.append(self.vocab[s])
            else:
                for ch in s:
                    b = _U2B.get(ch)
                    if b is not None:
                        ids.append(BYTE_OFFSET + b)
                    else:
                        ids.append(UNK_ID)
        return ids

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        out: list[int] = [self.bos_id] if add_bos else []
        s = str(text)
        if not s:
            if add_eos:
                out.append(self.eos_id)
            return out

        if self._hf_tok is not None and self.mode != "byte_baseline":
            out.extend(int(i) for i in self._hf_tok.encode(s, add_special_tokens=False).ids)
        else:
            # Handle embedded special tokens deterministically
            pos = 0
            special_list = sorted(self.special_tokens.keys(), key=len, reverse=True)
            while pos < len(s):
                matched = None
                if s[pos] == "<":
                    for sp in special_list:
                        if s.startswith(sp, pos):
                            matched = sp
                            break
                if matched is not None:
                    out.append(self.special_tokens[matched])
                    pos += len(matched)
                else:
                    nxt = s.find("<", pos + 1)
                    if nxt == -1:
                        nxt = len(s)
                    out.extend(self._byte_encode_chunk(s[pos:nxt]))
                    pos = nxt

        if add_eos:
            out.append(self.eos_id)
        return out

    def decode(self, ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        special_ids = set(self.special_tokens.values())
        buf = bytearray()
        parts: list[str] = []

        def _flush_bytes() -> None:
            if buf:
                parts.append(buf.decode("utf-8", errors="replace"))
                buf.clear()

        for tid_raw in ids:
            tid = int(tid_raw)
            if tid in special_ids:
                _flush_bytes()
                if not skip_special_tokens:
                    parts.append(self.id_to_token.get(tid, ""))
                continue
            tok = self.id_to_token.get(tid)
            if tok is None:
                continue
            if self.mode == "byte_baseline":
                if BYTE_OFFSET <= tid < BYTE_BASE_VOCAB:
                    buf.append(tid - BYTE_OFFSET)
                continue
            for ch in tok:
                b = _U2B.get(ch)
                if b is not None:
                    buf.append(b)
                else:
                    _flush_bytes()
                    parts.append(ch)
        _flush_bytes()
        return "".join(parts)

    def to_dict(self) -> dict[str, Any]:
        out = dict(self.artifact)
        out["schema"] = TOKENIZER_SCHEMA
        out["artifact_sha256"] = self.artifact_sha256
        return out

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        p.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> Xavier23Tokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls(data)
        expected = data.get("artifact_sha256")
        if expected and expected != tok.artifact_sha256:
            raise ValueError(f"TOKENIZER_SHA_MISMATCH: expected {expected} != actual {tok.artifact_sha256}")
        return tok


def build_byte_baseline_tokenizer(version: str = "x23-byte-v1") -> Xavier23Tokenizer:
    """Pure byte-level baseline tokenizer (14 specials + 256 raw bytes + padded to 384 for MXU)."""
    vocab: dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for b in range(256):
        vocab[_B2U[b]] = BYTE_OFFSET + b
    artifact = {
        "schema": TOKENIZER_SCHEMA,
        "version": version,
        "mode": "byte_baseline",
        "vocab_size": 384,  # 3 * 128 MXU-aligned
        "special_tokens": {tok: i for i, tok in enumerate(SPECIAL_TOKENS)},
        "vocab": vocab,
        "merges": [],
        "normalizer": "none_raw_utf8_bytes",
        "provenance": {"library": "stdlib", "source": "byte_baseline"},
    }
    return Xavier23Tokenizer(artifact)


def _train_bpe_pure_python(texts: Iterable[str], vocab_size: int, min_freq: int = 2) -> tuple[dict[str, int], list[tuple[str, str]]]:
    """Deterministic fallback BPE trainer used only if `tokenizers` library is unavailable."""
    from collections import Counter

    vocab: dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for b in range(256):
        vocab[_B2U[b]] = BYTE_OFFSET + b

    word_freqs: Counter[tuple[str, ...]] = Counter()
    for text in texts:
        for chunk in str(text).split():
            syms = tuple(_B2U[b] for b in (chunk + " ").encode("utf-8")[:64])
            if syms:
                word_freqs[syms] += 1

    merges: list[tuple[str, str]] = []
    target_merges = max(0, int(vocab_size) - len(vocab))
    for _ in range(target_merges):
        pair_counts: Counter[tuple[str, str]] = Counter()
        for syms, freq in word_freqs.items():
            for i in range(len(syms) - 1):
                pair_counts[(syms[i], syms[i + 1])] += freq
        if not pair_counts:
            break
        best_pair, best_freq = pair_counts.most_common(1)[0]
        if best_freq < min_freq:
            break
        new_tok = best_pair[0] + best_pair[1]
        if new_tok not in vocab:
            vocab[new_tok] = len(vocab)
        merges.append(best_pair)
        new_wf: Counter[tuple[str, ...]] = Counter()
        for syms, freq in word_freqs.items():
            out: list[str] = []
            i = 0
            while i < len(syms):
                if i + 1 < len(syms) and syms[i] == best_pair[0] and syms[i + 1] == best_pair[1]:
                    out.append(new_tok)
                    i += 2
                else:
                    out.append(syms[i])
                    i += 1
            new_wf[tuple(out)] += freq
        word_freqs = new_wf
    return vocab, merges


def train_shared_tokenizer(
    train_texts: Sequence[str],
    *,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    version: str = "x23-bpe-v1",
    min_freq: int = 2,
    provenance_note: str = "training_only_split",
) -> Xavier23Tokenizer:
    """Train one shared, frozen byte-level BPE tokenizer strictly on training-split text."""
    if not train_texts:
        raise ValueError("train_shared_tokenizer requires non-empty train_texts")
    vs = int(vocab_size)
    if vs < BYTE_BASE_VOCAB:
        raise ValueError(f"vocab_size ({vs}) must be >= {BYTE_BASE_VOCAB}")

    hf_json: str | None = None
    lib_ver = "stdlib_fallback"
    vocab: dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for b in range(256):
        vocab[_B2U[b]] = BYTE_OFFSET + b
    merges: list[tuple[str, str]] = []

    try:
        import tokenizers  # type: ignore[import-not-found]
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        lib_ver = f"tokenizers=={getattr(tokenizers, '__version__', 'unknown')}"
        tok = Tokenizer(models.BPE(byte_fallback=False))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()

        # Reserve exact slots: SPECIAL_TOKENS (0..13) + all 256 single bytes (14..269) via initial alphabet
        alphabet = [_B2U[b] for b in range(256)]
        trainer = trainers.BpeTrainer(
            vocab_size=vs,
            min_frequency=max(1, int(min_freq)),
            special_tokens=list(SPECIAL_TOKENS),
            initial_alphabet=alphabet,
            show_progress=False,
        )
        tok.train_from_iterator(iter(train_texts), trainer=trainer)
        hf_json = tok.to_str()
        parsed = json.loads(hf_json)
        raw_vocab = parsed["model"]["vocab"]
        vocab = {str(k): int(v) for k, v in raw_vocab.items()}
        # Ensure all merges are normalized to 2-string tuples
        raw_merges = parsed["model"].get("merges", [])
        merges = []
        for m in raw_merges:
            if isinstance(m, list) and len(m) == 2:
                merges.append((str(m[0]), str(m[1])))
            elif isinstance(m, str):
                parts = m.split(" ", 1)
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))
    except Exception:
        vocab, merges = _train_bpe_pure_python(train_texts, vs, min_freq=min_freq)

    text_digest = hashlib.sha256("\n".join(str(t) for t in train_texts[:5000]).encode("utf-8")).hexdigest()
    artifact = {
        "schema": TOKENIZER_SCHEMA,
        "version": version,
        "mode": "bpe_byte_fallback",
        "vocab_size": vs,
        "actual_defined_tokens": len(vocab),
        "special_tokens": {tok: int(vocab.get(tok, i)) for i, tok in enumerate(SPECIAL_TOKENS)},
        "vocab": vocab,
        "merges": [[a, b] for a, b in merges],
        "normalizer": "none_byte_level",
        "hf_tokenizer_json": hf_json,
        "provenance": {
            "library": lib_ver,
            "train_text_count": len(train_texts),
            "train_sample_sha256": text_digest,
            "note": provenance_note,
        },
    }
    return Xavier23Tokenizer(artifact)


def tokenizer_diagnostics(
    tok: Xavier23Tokenizer,
    texts_by_domain: Mapping[str, Sequence[str]],
    *,
    max_seq_check: int = 128,
) -> dict[str, Any]:
    """Measure fertility, bytes/token, fallback/UNK rates, round-trip integrity, and domain fragmentation."""
    byte_tok = build_byte_baseline_tokenizer()
    total_bytes = 0
    total_toks = 0
    total_words = 0
    total_unk = 0
    roundtrip_exact = 0
    roundtrip_total = 0
    truncated_count = 0
    per_domain: dict[str, Any] = {}

    for dom, texts in sorted(texts_by_domain.items()):
        d_bytes = d_toks = d_words = d_unk = d_rt_ok = d_trunc = 0
        for s in texts:
            txt = str(s)
            ids = tok.encode(txt)
            b_len = len(txt.encode("utf-8"))
            w_len = max(1, len(txt.split()))
            d_bytes += b_len
            d_toks += len(ids)
            d_words += w_len
            d_unk += sum(1 for i in ids if i == tok.special_tokens.get("<UNK>", UNK_ID))
            if len(ids) > max_seq_check:
                d_trunc += 1
            dec = tok.decode(ids, skip_special_tokens=False)
            if dec == txt:
                d_rt_ok += 1
        n = max(1, len(texts))
        per_domain[dom] = {
            "samples": len(texts),
            "bytes_per_token": round(d_bytes / max(1, d_toks), 4),
            "tokens_per_word": round(d_toks / max(1, d_words), 4),
            "unk_rate": round(d_unk / max(1, d_toks), 6),
            "roundtrip_exact_rate": round(d_rt_ok / n, 6),
            "truncation_rate_at_128": round(d_trunc / n, 6),
        }
        total_bytes += d_bytes
        total_toks += d_toks
        total_words += d_words
        total_unk += d_unk
        roundtrip_exact += d_rt_ok
        roundtrip_total += len(texts)
        truncated_count += d_trunc

    # Byte baseline comparison over identical underlying text
    bb_toks = sum(len(byte_tok.encode(str(s))) for texts in texts_by_domain.values() for s in texts)
    return {
        "tokenizer_version": tok.version,
        "artifact_sha256": tok.artifact_sha256,
        "vocab_size": tok.vocab_size,
        "actual_defined_tokens": len(tok.vocab),
        "bytes_per_token": round(total_bytes / max(1, total_toks), 4),
        "tokens_per_word": round(total_toks / max(1, total_words), 4),
        "compression_vs_byte_baseline": round(bb_toks / max(1, total_toks), 4),
        "unk_rate": round(total_unk / max(1, total_toks), 6),
        "roundtrip_exact_rate": round(roundtrip_exact / max(1, roundtrip_total), 6),
        "truncation_rate_at_128": round(truncated_count / max(1, roundtrip_total), 6),
        "per_domain": per_domain,
    }


def bits_per_byte(mean_nll_nats: float, total_tokens: int, total_utf8_bytes: int) -> float:
    """Compute tokenizer-independent Bits Per Byte (BPB) over identical underlying text."""
    if total_utf8_bytes <= 0 or total_tokens <= 0:
        return float("nan")
    total_bits = float(mean_nll_nats) * float(total_tokens) / math.log(2.0)
    return round(total_bits / float(total_utf8_bytes), 6)


def extend_vocabulary_fork(
    base_tok: Xavier23Tokenizer,
    new_train_texts: Sequence[str],
    *,
    extra_merges: int = 128,
    new_version: str = "x23-bpe-v1-ext",
) -> tuple[Xavier23Tokenizer, dict[str, Any]]:
    """Separate-fork vocabulary extension preserving 100% of existing token IDs and mapping."""
    from collections import Counter

    if base_tok.mode == "byte_baseline":
        raise ValueError("Cannot extend byte_baseline tokenizer")
    vocab = dict(base_tok.vocab)
    merges = list(base_tok.merges)
    old_size = base_tok.vocab_size

    # Find new frequent merges strictly on new_train_texts
    pair_counts: Counter[tuple[str, str]] = Counter()
    for txt in new_train_texts:
        ids = base_tok.encode(str(txt))
        toks = [base_tok.id_to_token.get(i, "") for i in ids if i not in base_tok.special_tokens.values()]
        for i in range(len(toks) - 1):
            a, b = toks[i], toks[i + 1]
            if a and b and (a + b) not in vocab:
                pair_counts[(a, b)] += 1

    added: list[tuple[str, int]] = []
    next_id = max(vocab.values(), default=-1) + 1
    for (a, b), freq in pair_counts.most_common(int(extra_merges)):
        if freq < 2:
            break
        merged = a + b
        if merged in vocab:
            continue
        vocab[merged] = next_id
        merges.append((a, b))
        added.append((merged, next_id))
        next_id += 1

    new_vocab_size = ((max(old_size, next_id) + 127) // 128) * 128
    art = dict(base_tok.artifact)
    art.update({
        "version": new_version,
        "vocab_size": new_vocab_size,
        "actual_defined_tokens": len(vocab),
        "vocab": vocab,
        "merges": [[a, b] for a, b in merges],
        "hf_tokenizer_json": None,  # force exact pure-Python merge list matching new IDs
        "provenance": {
            **base_tok.provenance,
            "parent_sha256": base_tok.artifact_sha256,
            "added_tokens": len(added),
            "fork": "separate_boundary_extension",
        },
    })
    new_tok = Xavier23Tokenizer(art)
    # Verify 100% old ID invariance
    for k, v in base_tok.vocab.items():
        if new_tok.vocab.get(k) != v:
            raise RuntimeError(f"OLD_TOKEN_ID_MUTATED: {k} {v} -> {new_tok.vocab.get(k)}")
    diff_info = {
        "parent_sha256": base_tok.artifact_sha256,
        "new_sha256": new_tok.artifact_sha256,
        "old_vocab_size": old_size,
        "new_vocab_size": new_vocab_size,
        "added_token_count": len(added),
        "sample_added_tokens": [t for t, _ in added[:16]],
    }
    return new_tok, diff_info


def migrate_lm_embeddings_for_fork(model: Any, optimizer: Any | None, new_vocab_size: int) -> dict[str, Any]:
    """Migrate tied embedding/lm_head rows and AdamW state cleanly without losing old-ID weights."""
    import torch

    old_emb = model.embed
    old_n, dim = old_emb.weight.shape
    if int(new_vocab_size) <= old_n:
        raise ValueError(f"new_vocab_size ({new_vocab_size}) must exceed current ({old_n})")
    new_emb = torch.nn.Embedding(int(new_vocab_size), dim, padding_idx=old_emb.padding_idx)
    with torch.no_grad():
        new_emb.weight[:old_n].copy_(old_emb.weight.detach())
        # Initialize new rows to mean embedding + tiny noise (stable loss at boundary)
        mean_vec = old_emb.weight[:old_n].detach().mean(dim=0, keepdim=True)
        new_emb.weight[old_n:].copy_(mean_vec.expand(int(new_vocab_size) - old_n, dim))
    new_emb = new_emb.to(device=old_emb.weight.device, dtype=old_emb.weight.dtype)

    old_param = old_emb.weight
    model.embed = new_emb
    model.lm_head = torch.nn.Linear(dim, int(new_vocab_size), bias=False).to(
        device=old_emb.weight.device, dtype=old_emb.weight.dtype
    )
    model.lm_head.weight = model.embed.weight  # keep tied

    migrated_opt = False
    if optimizer is not None:
        old_state = optimizer.state.pop(old_param, None)
        for pg in optimizer.param_groups:
            for idx, p in enumerate(pg["params"]):
                if p is old_param:
                    pg["params"][idx] = model.embed.weight
        if old_state is not None:
            new_state = {}
            for k, v in old_state.items():
                if isinstance(v, torch.Tensor) and v.shape == old_param.shape:
                    buf = torch.zeros_like(model.embed.weight, dtype=v.dtype, device=v.device)
                    buf[:old_n].copy_(v)
                    new_state[k] = buf
                else:
                    new_state[k] = v
            optimizer.state[model.embed.weight] = new_state
            migrated_opt = True

    return {
        "old_vocab_size": int(old_n),
        "new_vocab_size": int(new_vocab_size),
        "migrated_optimizer_state": migrated_opt,
        "tied_verified": model.lm_head.weight is model.embed.weight,
    }
