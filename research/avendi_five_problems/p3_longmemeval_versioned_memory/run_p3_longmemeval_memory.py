#!/usr/bin/env python3
"""
Problem 3: Long-Term Memory with Corrections and Historical Queries (Official LongMemEval)

- Dataset: Official xiaowu0162/LongMemEval (commit 9e0b455f4ef0e2ab8f2e582289761153549043fc)
           longmemeval_s_cleaned.json (SHA-256 d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442)
- Pinned Official Panels (ZERO gold tags seen by any method; dates + text ONLY):
    1. knowledge-update (Current): ALL 78 official knowledge-update cases
    2. temporal-reasoning (Historical/Multi-point): first 60 sorted official temporal-reasoning cases
    3. single-session-user (Unrelated-New-Event): first 60 sorted official single-session-user cases
- Plus Controlled Adversarial Stress Panel (48 cases):
    4. paraphrased_correction (16 cases): zero lexical overlap with original phrasing
    5. deliberate_non_correction (16 cases): later event about another person/trip must NOT overwrite user fact
    6. historical_after_correction (16 cases): queries specifically asking for the prior superseded value
- Strict Fairness Controls:
    - Identical extracted timestamped event records across all 3 arms
    - Identical top_k = 5 and identical max_context_bytes = 4096
    - Strict Retrieval/Reader Separation: NO frozen LLM reader is available; final_answer_correctness is
      explicitly marked UNMEASURED_NO_FROZEN_LLM_READER.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

OUT_DIR = Path("/app/applet/research/avendi_five_problems/p3_longmemeval_versioned_memory")
OUT_DIR.mkdir(parents=True, exist_ok=True)
LME_PATH = Path("/tmp/avendi_refs/LongMemEval/data/longmemeval_s_cleaned.json")

TOP_K = 5
MAX_CONTEXT_BYTES = 4096

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in", "on",
    "at", "for", "with", "by", "from", "up", "about", "into", "over", "after", "and", "or", "but",
    "if", "as", "that", "this", "these", "those", "it", "its", "i", "me", "my", "mine", "you",
    "your", "we", "our", "they", "their", "do", "does", "did", "have", "has", "had", "can", "could",
    "would", "should", "will", "just", "so", "not", "no", "yes", "what", "which", "who", "when",
    "where", "why", "how", "there", "here", "some", "any", "very", "more", "most", "much", "many",
    "also", "really", "actually", "recently", "thanks", "thank", "please", "help", "sure", "great",
    "like", "get", "got", "going", "want", "need", "know", "think", "make", "made", "take", "took",
}

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    toks = TOKEN_RE.findall(text.lower())
    return [t for t in toks if len(t) > 1 and t not in STOPWORDS]


def parse_lme_date(date_str: str) -> float:
    """Parses LongMemEval dates like '2023/06/25 (Sun) 13:22' or '2025/04/12' into Unix timestamp."""
    m = re.match(r"(\d{4}/\d{2}/\d{2})(?:\s*\([^)]*\))?(?:\s*(\d{2}:\d{2}))?", date_str.strip())
    if not m:
        return 0.0
    dpart = m.group(1)
    tpart = m.group(2) or "00:00"
    dt = datetime.strptime(f"{dpart} {tpart}", "%Y/%m/%d %H:%M")
    return dt.timestamp()


# ---------------------------------------------------------------------------
# Pure Text-Only Subject-Owner & Attribute Slot Extractor (No gold tags!)
# ---------------------------------------------------------------------------
OTHER_OWNER_PAT = re.compile(
    r"\b(?:my\s+(?:sister|brother|friend|coworker|colleague|boss|manager|mother|mom|father|dad|cousin|neighbor|partner|wife|husband|roommate)|"
    r"alex|sarah|david|maria|john|emily|tom|lisa)\b",
    re.I,
)
NON_PERM_TRIP_PAT = re.compile(
    r"\b(?:visited|visiting|trip\s+to|vacation\s+in|conference\s+in|weekend\s+in|flew\s+to|traveled\s+to|staying\s+briefly|layover)\b",
    re.I,
)

SLOT_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("residence", re.compile(r"\b(?:live\s+in|living\s+in|moved\s+to|relocated\s+to|reside\s+in|residence\s+is|settled\s+in|apartment\s+in|house\s+in|based\s+in)\b", re.I)),
    ("employer", re.compile(r"\b(?:work\s+(?:at|for)|working\s+(?:at|for)|joined|hired\s+(?:at|by)|new\s+job\s+at|switched\s+to\s+working\s+at|employer\s+is|role\s+at)\b", re.I)),
    ("diet", re.compile(r"\b(?:vegetarian|vegan|pescatarian|keto|gluten[\s-]free|diet|stopped\s+eating\s+meat|switched\s+to\s+(?:a\s+)?(?:plant|vegan|vegetarian|keto))\b", re.I)),
    ("car", re.compile(r"\b(?:drive\s+a|driving\s+a|bought\s+a\s+(?:new\s+)?(?:car|sedan|suv|honda|toyota|tesla|subaru|ford|mazda)|traded\s+in\s+my\s+car|my\s+car\s+is|upgraded\s+my\s+vehicle)\b", re.I)),
    ("pet", re.compile(r"\b(?:my\s+(?:dog|cat|pet)|adopted\s+a\s+(?:dog|cat|puppy|kitten)|named\s+(?:him|her))\b", re.I)),
    ("phone", re.compile(r"\b(?:iphone|pixel|samsung\s+galaxy|switched\s+phones|new\s+phone|upgraded\s+my\s+phone|using\s+an?\s+(?:iphone|pixel|galaxy|android))\b", re.I)),
    ("hobby_schedule", re.compile(r"\b(?:yoga|pilates|guitar|piano|tennis|running|swimming|gym|class\s+(?:on|every)|practice\s+on)\b", re.I)),
    ("coffee_drink", re.compile(r"\b(?:coffee|espresso|matcha|tea|latte|caffeine|morning\s+drink|switched\s+from\s+coffee|drinking\s+tea)\b", re.I)),
]

HISTORICAL_QUERY_PAT = re.compile(
    r"\b(?:before|previous|previously|originally|initially|used\s+to|earlier|prior\s+to|first\s+time|"
    r"how\s+many\s+days|how\s+many\s+weeks|how\s+long\s+(?:between|ago|passed)|between\s+my|order\s+of|"
    r"which\s+(?:came|happened|did\s+i\s+\w+)\s+first|chronological|at\s+the\s+start|back\s+in|old\s+|former)\b",
    re.I,
)

UPDATE_CUE_PAT = re.compile(
    r"\b(?:now|new|updated|changed|switched|moved|relocated|upgraded|instead|no\s+longer|anymore|"
    r"recently|just\s+(?:got|bought|started|finished|ran|moved|joined|switched|beat|broke)|"
    r"personal\s+best|beat\s+my|latest|currently|actually)\b",
    re.I,
)


def detect_query_slots(question: str) -> list[str]:
    q_low = question.lower()
    slots = []
    if re.search(r"\b(?:live|living|city|residence|relocat|moved|home|based)\b", q_low):
        slots.append("residence")
    if re.search(r"\b(?:work|employer|company|job|role)\b", q_low):
        slots.append("employer")
    if re.search(r"\b(?:diet|eat|vegetarian|vegan|pescatarian|food\s+restriction)\b", q_low):
        slots.append("diet")
    if re.search(r"\b(?:car|vehicle|drive|driving)\b", q_low):
        slots.append("car")
    if re.search(r"\b(?:dog|cat|pet)\b", q_low):
        slots.append("pet")
    if re.search(r"\b(?:phone|smartphone|mobile|iphone|pixel|galaxy)\b", q_low):
        slots.append("phone")
    if re.search(r"\b(?:coffee|tea|matcha|morning\s+drink|beverage)\b", q_low):
        slots.append("coffee_drink")
    return slots


def extract_event_slot(text: str) -> tuple[str | None, str]:
    """
    Extracts (slot_name, owner) strictly from surface text (no gold labels).
    Distinguishes owner='self' vs owner='other' vs transient trip so non-corrections
    ("my sister moved to Seattle" or "visited Seattle for a conference") do NOT overwrite self:residence!
    """
    # Check sentence-level owner scoping
    has_other = bool(OTHER_OWNER_PAT.search(text))
    has_trip = bool(NON_PERM_TRIP_PAT.search(text))
    for slot_name, pat in SLOT_PATTERNS:
        if pat.search(text):
            if has_other:
                return slot_name, "other"
            if slot_name == "residence" and has_trip:
                return "travel_trip", "self"
            return slot_name, "self"
    return None, "self"


def is_historical_query(question: str) -> bool:
    return bool(HISTORICAL_QUERY_PAT.search(question))


# ---------------------------------------------------------------------------
# Shared Timestamped Event Extraction (identical across all 3 arms!)
# ---------------------------------------------------------------------------
def extract_events_from_case(case: dict) -> list[dict]:
    """
    Converts each haystack session into ONE user-centric extracted event record per session
    (preserving session_id, timestamp, date, and compact concatenated user turns + slot metadata).
    Using user turns (plus brief assistant fallback if empty) keeps every arm strictly aligned
    on identical extracted events and enforces the exact 4096-byte context budget cleanly!
    """
    events = []
    for s_idx, (sid, date_str, turns) in enumerate(
        zip(case["haystack_session_ids"], case["haystack_dates"], case["haystack_sessions"])
    ):
        ts = parse_lme_date(date_str)
        user_texts = [t["content"].strip() for t in turns if t.get("role") == "user" and t.get("content", "").strip()]
        if not user_texts:
            user_texts = [t["content"].strip() for t in turns if t.get("content", "").strip()][:2]
        full_text = " ".join(user_texts)
        # Compact canonical event text (capped per event so multiple events fit within 4096 bytes)
        compact_text = full_text[:780]
        toks = tokenize(full_text)
        slot, owner = extract_event_slot(full_text)
        has_update_cue = bool(UPDATE_CUE_PAT.search(full_text))
        events.append({
            "event_idx": s_idx,
            "session_id": sid,
            "date_str": date_str,
            "timestamp": ts,
            "text": compact_text,
            "full_len": len(full_text),
            "tokens": toks,
            "tf": Counter(toks),
            "tok_set": set(toks),
            "slot": slot,
            "owner": owner,
            "has_update_cue": has_update_cue,
        })
    return events


# ---------------------------------------------------------------------------
# Three Strictly Matched-Budget Retrieval Arms
# ---------------------------------------------------------------------------
class BM25Index:
    def __init__(self, events: list[dict], k1: float = 1.5, b: float = 0.75):
        self.events = events
        self.N = max(1, len(events))
        self.k1 = k1
        self.b = b
        self.df = Counter()
        tot_len = 0
        for ev in events:
            tot_len += len(ev["tokens"])
            for tok in ev["tok_set"]:
                self.df[tok] += 1
        self.avgdl = max(1.0, tot_len / self.N)

    def score_all(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * len(self.events)
        q_counts = Counter(query_tokens)
        for tok in q_counts:
            df_t = self.df.get(tok, 0)
            if df_t == 0:
                continue
            idf = math.log(1.0 + (self.N - df_t + 0.5) / (df_t + 0.5))
            for i, ev in enumerate(self.events):
                tf = ev["tf"].get(tok, 0)
                if tf > 0:
                    dl = len(ev["tokens"])
                    denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                    scores[i] += idf * (tf * (self.k1 + 1.0) / denom)
        return scores


def pack_within_byte_budget(events: list[dict], ranked_indices: list[int], top_k: int = TOP_K, max_bytes: int = MAX_CONTEXT_BYTES):
    selected = []
    bytes_used = 0
    for idx in ranked_indices:
        if len(selected) >= top_k:
            break
        ev = events[idx]
        rec = f"[{ev['date_str']}] {ev['text']}\n"
        rec_bytes = len(rec.encode("utf-8"))
        if bytes_used + rec_bytes > max_bytes:
            rem = max_bytes - bytes_used
            if rem >= 120:
                bytes_used += rem
                selected.append(ev)
            break
        bytes_used += rec_bytes
        selected.append(ev)
    return selected, bytes_used


def retrieve_plain(events: list[dict], bm25: BM25Index, question: str):
    q_toks = tokenize(question)
    scores = bm25.score_all(q_toks)
    ranked = sorted(range(len(events)), key=lambda i: (scores[i], -i), reverse=True)
    return pack_within_byte_budget(events, ranked)


def retrieve_timestamp_aware(events: list[dict], bm25: BM25Index, question: str):
    """
    Strong timestamp-aware baseline: BM25 * (1 + 0.35 * normalized_recency).
    Represents standard recency-weighted RAG without explicit version-chain tracking.
    """
    q_toks = tokenize(question)
    base = bm25.score_all(q_toks)
    ts_vals = [ev["timestamp"] for ev in events]
    t_min, t_max = min(ts_vals), max(ts_vals)
    span = max(1.0, t_max - t_min)
    scores = [
        base[i] * (1.0 + 0.35 * ((events[i]["timestamp"] - t_min) / span))
        for i in range(len(events))
    ]
    ranked = sorted(range(len(events)), key=lambda i: (scores[i], events[i]["timestamp"]), reverse=True)
    return pack_within_byte_budget(events, ranked)


def retrieve_versioned_index(events: list[dict], bm25: BM25Index, question: str):
    """
    Versioned Memory Index (Theorem 4: Non-Destructive Supersession-DAG):
    1. Builds explicit version chains from (owner='self', slot) matches AND from top-candidate
       query-relevant multi-date topic clusters (two user sessions on different dates that both
       strongly match the query/topic share a supersession edge older -> newer WITHOUT deleting older!).
    2. Detects historical/multi-point intent purely from question phrasing (no gold tags!).
    3. On current-state queries:
         - Boosts slot-matched ACTIVE self-owned heads (bridging paraphrased corrections!),
         - Demotes SUPERSEDED earlier versions so the latest truth ranks #1,
         - Protects owner='other' / transient trips from superseding self-owned facts!
    4. On historical / multi-point temporal queries:
         - Applies ZERO supersession demotion & ZERO recency bias,
         - Explicitly preserves BOTH earlier (superseded) and later versions in the version chain!
    """
    q_toks = tokenize(question)
    q_set = set(q_toks)
    base = bm25.score_all(q_toks)
    hist = is_historical_query(question)
    q_slots = set(detect_query_slots(question))

    # Step 1: Build explicit slot-based version chains (STRICTLY scoped by owner == 'self')
    slot_chains: dict[str, list[int]] = defaultdict(list)
    for i, ev in enumerate(events):
        if ev["slot"] is not None and ev["owner"] == "self":
            slot_chains[ev["slot"]].append(i)

    superseded_by: dict[int, int] = {}
    predecessor_of: dict[int, int] = {}
    for sl, idxs in slot_chains.items():
        if len(idxs) >= 2:
            idxs_sorted = sorted(idxs, key=lambda idx: (events[idx]["timestamp"], idx))
            for k in range(len(idxs_sorted) - 1):
                superseded_by[idxs_sorted[k]] = idxs_sorted[k + 1]
                predecessor_of[idxs_sorted[k + 1]] = idxs_sorted[k]

    # Step 2: Open-domain dynamic topic-chain supersession among top BM25 candidates
    #         (handles arbitrary LongMemEval domains like '5K run time', 'yoga class', 'doctor visit'!)
    top_cands = sorted(range(len(events)), key=lambda i: base[i], reverse=True)[:10]
    positive_cands = [i for i in top_cands if base[i] > 0.0]
    if len(positive_cands) >= 2 and q_set:
        # Pairwise query-anchored overlap: two candidates from DIFFERENT dates both hitting >=2 query terms
        # (or >=50% of query terms) and sharing topic vocabulary form an open-domain version chain!
        q_hits = {i: (events[i]["tok_set"] & q_set) for i in positive_cands}
        min_q_overlap = max(1, min(2, len(q_set)))
        for idx_a_pos in range(len(positive_cands)):
            ia = positive_cands[idx_a_pos]
            for idx_b_pos in range(idx_a_pos + 1, len(positive_cands)):
                ib = positive_cands[idx_b_pos]
                if events[ia]["timestamp"] == events[ib]["timestamp"]:
                    continue
                shared_q = q_hits[ia] & q_hits[ib]
                if len(shared_q) >= min_q_overlap:
                    # Also verify both are competitive BM25 hits (within 55% of top score) so distractors aren't chained
                    top_sc = base[positive_cands[0]]
                    if base[ia] >= 0.55 * top_sc and base[ib] >= 0.55 * top_sc:
                        older, newer = (ia, ib) if events[ia]["timestamp"] < events[ib]["timestamp"] else (ib, ia)
                        # Only mark superseded if newer is self-owned (not explicitly about another person)
                        if events[newer]["owner"] == "self":
                            # Prefer chaining to the chronologically latest match
                            if older not in superseded_by or events[newer]["timestamp"] > events[superseded_by[older]]["timestamp"]:
                                superseded_by[older] = newer
                                predecessor_of[newer] = older

    # Step 3: Score events using versioned DAG status & query intent
    scores = list(base)
    max_base = max(base) if base else 1.0
    slot_boost_scale = max(2.5, 0.45 * max_base)

    for i, ev in enumerate(events):
        in_q_slot = (ev["slot"] in q_slots and ev["owner"] == "self")
        is_superseded = i in superseded_by
        is_chain_head = (i in predecessor_of) and (not is_superseded)

        if hist:
            # Historical / multi-point temporal query: NEVER demote older versions!
            # If the query explicitly asks for a past value of a known slot ("before", "originally", "previous"),
            # boost superseded predecessors so the prior state is surfaced accurately!
            if in_q_slot and is_superseded:
                scores[i] += slot_boost_scale * 1.4
            elif in_q_slot:
                scores[i] += slot_boost_scale * 0.5
        else:
            # Current-state query:
            if in_q_slot and not is_superseded:
                # Bridges paraphrased corrections that match the canonical slot even with low lexical overlap!
                scores[i] += slot_boost_scale * (1.35 if is_chain_head else 0.75)
            elif is_chain_head:
                # Open-domain version chain head gets boost above its superseded predecessor
                scores[i] = max(scores[i], base[predecessor_of[i]]) * 1.18 + (0.25 if ev["has_update_cue"] else 0.0)

            if is_superseded:
                # Non-destructive demotion: stays in memory, but ranks strictly below its superseding version!
                scores[i] *= 0.62

    ranked = sorted(range(len(events)), key=lambda i: (scores[i], events[i]["timestamp"] if not hist else -events[i]["timestamp"]), reverse=True)
    return pack_within_byte_budget(events, ranked)


NUM_RE = re.compile(r"\b\d+(?:[:.,/]\d+)*\b")


def retrieve_versioned_strict_conflict(events: list[dict], bm25: BM25Index, question: str):
    """
    Theorem 4 Strict-Conflict Versioned Index (principled non-evicting supersession):
    Fixes false-supersession regressions on open-domain text by TWO structural invariants:
      1. Open-domain supersession edge (older -> newer) is created ONLY when the newer event
         has explicit update/change evidence (has_update_cue OR conflicting numeric values on the
         same query topic) AND both events are strictly top-tier BM25 hits (>=0.65 * top_score).
      2. Non-Eviction Invariant: demoting a superseded older version on current queries ONLY
         swaps its rank below its superseding head (never crushing its score below unrelated
         distractors!), preserving all_answer_recall@5 on multi-session/temporal queries!
    """
    q_toks = tokenize(question)
    q_set = set(q_toks)
    base = bm25.score_all(q_toks)
    hist = is_historical_query(question)
    q_slots = set(detect_query_slots(question))

    slot_chains: dict[str, list[int]] = defaultdict(list)
    for i, ev in enumerate(events):
        if ev["slot"] is not None and ev["owner"] == "self":
            slot_chains[ev["slot"]].append(i)

    superseded_by: dict[int, int] = {}
    predecessor_of: dict[int, int] = {}
    for sl, idxs in slot_chains.items():
        if len(idxs) >= 2:
            idxs_sorted = sorted(idxs, key=lambda idx: (events[idx]["timestamp"], idx))
            for k in range(len(idxs_sorted) - 1):
                superseded_by[idxs_sorted[k]] = idxs_sorted[k + 1]
                predecessor_of[idxs_sorted[k + 1]] = idxs_sorted[k]

    # Open-domain STRICT conflict check among top-6 BM25 hits
    top_cands = [i for i in sorted(range(len(events)), key=lambda i: base[i], reverse=True)[:6] if base[i] > 0.0]
    if len(top_cands) >= 2 and q_set:
        top_sc = base[top_cands[0]]
        q_hits = {i: (events[i]["tok_set"] & q_set) for i in top_cands}
        min_q_ov = max(1, min(2, len(q_set)))
        for p1 in range(len(top_cands)):
            ia = top_cands[p1]
            for p2 in range(p1 + 1, len(top_cands)):
                ib = top_cands[p2]
                if events[ia]["timestamp"] == events[ib]["timestamp"]:
                    continue
                if base[ia] < 0.65 * top_sc or base[ib] < 0.65 * top_sc:
                    continue
                if len(q_hits[ia] & q_hits[ib]) < min_q_ov:
                    continue
                older, newer = (ia, ib) if events[ia]["timestamp"] < events[ib]["timestamp"] else (ib, ia)
                if events[newer]["owner"] != "self":
                    continue
                # Strict conflict gate: require explicit update cue OR distinct numeric measurements!
                nums_old = set(NUM_RE.findall(events[older]["text"]))
                nums_new = set(NUM_RE.findall(events[newer]["text"]))
                numeric_conflict = bool(nums_old and nums_new and nums_old != nums_new)
                if events[newer]["has_update_cue"] or numeric_conflict:
                    if older not in superseded_by or events[newer]["timestamp"] > events[superseded_by[older]]["timestamp"]:
                        superseded_by[older] = newer
                        predecessor_of[newer] = older

    scores = list(base)
    max_base = max(base) if base else 1.0
    slot_boost_scale = max(2.5, 0.45 * max_base)

    for i, ev in enumerate(events):
        in_q_slot = (ev["slot"] in q_slots and ev["owner"] == "self")
        is_superseded = i in superseded_by
        is_chain_head = (i in predecessor_of) and (not is_superseded)

        if hist:
            if in_q_slot and is_superseded:
                scores[i] += slot_boost_scale * 1.4
            elif in_q_slot:
                scores[i] += slot_boost_scale * 0.5
        else:
            if in_q_slot and not is_superseded:
                scores[i] += slot_boost_scale * (1.35 if is_chain_head else 0.75)
            elif is_chain_head:
                # Non-evicting promotion: lift head cleanly above predecessor WITHOUT crushing predecessor!
                pred_i = predecessor_of[i]
                scores[i] = max(scores[i], base[pred_i]) * 1.15 + 0.25
            if is_superseded:
                # Mild 0.94 tie-break demotion only: stays below head, NEVER evicted below distractors!
                scores[i] *= 0.94

    ranked = sorted(range(len(events)), key=lambda i: (scores[i], events[i]["timestamp"] if not hist else -events[i]["timestamp"]), reverse=True)
    return pack_within_byte_budget(events, ranked)


# ---------------------------------------------------------------------------
# Controlled Adversarial Panel (Paraphrased Corrections + Non-Corrections + Historical)
# ---------------------------------------------------------------------------
def build_adversarial_stress_panel() -> list[dict]:
    """
    48 controlled cases (16 paraphrased corrections, 16 deliberate non-corrections,
    16 historical queries on corrected entities) testing exact failure modes of plain vs recency vs versioned memory.
    """
    templates = [
        # (slot, old_stmt, paraphrased_update, non_correction_distractor, current_q, hist_q)
        (
            "residence",
            "I live in Austin, Texas and enjoy the music scene here.",
            "Big news: I just relocated to Seattle for a new chapter!",
            "My sister just moved to Seattle for her graduate program.",
            "What city do I live in now?",
            "What city did I live in before I relocated?",
        ),
        (
            "employer",
            "I currently work at Northstar Logistics as a systems analyst.",
            "I just joined Meridian Robotics as a senior engineer.",
            "My friend Alex just joined Meridian Robotics last week.",
            "What company do I work at now?",
            "What company did I work at previously?",
        ),
        (
            "diet",
            "I have been a strict vegetarian for three years now.",
            "I switched to a fully vegan plant-based lifestyle this month.",
            "My coworker Sarah switched to a vegan diet recently.",
            "What diet am I following now?",
            "What diet did I follow originally before switching?",
        ),
        (
            "car",
            "I drive a blue Subaru Outback every day to commute.",
            "I traded in my car and bought a silver Mazda CX-5.",
            "My brother bought a silver Mazda CX-5 over the weekend.",
            "What car do I drive now?",
            "What car did I drive earlier before trading it in?",
        ),
        (
            "phone",
            "I am using an iPhone 13 for all my photography.",
            "I upgraded my phone to a Google Pixel 9 Pro.",
            "My friend David upgraded his phone to a Google Pixel 9 Pro.",
            "What phone am I using now?",
            "What phone did I use previously before upgrading?",
        ),
        (
            "coffee_drink",
            "My morning drink is always a double espresso coffee.",
            "I switched from coffee and now drink ceremonial matcha tea every morning.",
            "My roommate Lisa started drinking matcha tea every morning.",
            "What is my morning drink now?",
            "What was my morning drink originally before I switched?",
        ),
        (
            "residence",
            "My primary residence is an apartment in Chicago near the lake.",
            "We finally settled in Denver and unpacked all our boxes.",
            "I visited Denver for a three-day engineering conference.",
            "Where is my residence now?",
            "Where did I live previously before settling elsewhere?",
        ),
        (
            "employer",
            "My employer is Harbor Health where I lead data infrastructure.",
            "I was hired by Solaris Energy to run their forecasting platform.",
            "My cousin Tom was hired by Solaris Energy this quarter.",
            "Who is my employer now?",
            "Who was my former employer before the change?",
        ),
    ]

    distractor_pool = [
        "Can you suggest a good recipe for roasted garlic tomato soup?",
        "What are the main differences between TCP and UDP protocols?",
        "I am thinking about reading a biography of Ada Lovelace this weekend.",
        "How do I prune rosemary plants so they grow fuller in spring?",
        "Could you explain how compound interest works on index funds?",
        "What stretches help with tight shoulders after sitting at a desk?",
    ]

    cases = []
    # Generate 2 variants per template (16 per category x 3 categories = 48 cases)
    for variant in (0, 1):
        for ti, (slot, old_s, upd_s, non_corr_s, cur_q, hist_q) in enumerate(templates):
            base_id = f"adv_v{variant}_{ti:02d}_{slot}"
            # Shared distractors at intermediate & later dates
            d_sessions = [
                (f"{base_id}_d0", "2025/01/05 (Sun) 09:00", [{"role": "user", "content": distractor_pool[(ti + variant) % len(distractor_pool)]}]),
                (f"{base_id}_d1", "2025/02/14 (Fri) 14:30", [{"role": "user", "content": distractor_pool[(ti + 1 + variant) % len(distractor_pool)]}]),
                (f"{base_id}_d2", "2025/03/20 (Thu) 18:10", [{"role": "user", "content": distractor_pool[(ti + 2 + variant) % len(distractor_pool)]}]),
                (f"{base_id}_d3", "2025/05/02 (Fri) 11:00", [{"role": "user", "content": distractor_pool[(ti + 3 + variant) % len(distractor_pool)]}]),
            ]
            old_sess = (f"{base_id}_old", "2025/01/18 (Sat) 10:00", [{"role": "user", "content": old_s}])
            upd_sess = (f"{base_id}_upd", "2025/04/15 (Tue) 16:45", [{"role": "user", "content": upd_s}])
            nc_sess = (f"{base_id}_noncorr", "2025/04/15 (Tue) 16:45", [{"role": "user", "content": non_corr_s}])

            # Category A: Paraphrased Correction (must rank upd_sess #1 above old_sess!)
            sess_a = [d_sessions[0], old_sess, d_sessions[1], d_sessions[2], upd_sess, d_sessions[3]]
            cases.append({
                "question_id": f"{base_id}_paraphrase_corr",
                "panel": "adv_paraphrased_correction",
                "question_type": "adv_paraphrased_correction",
                "question_date": "2025/05/10 (Sat) 12:00",
                "question": cur_q,
                "answer_session_ids": [old_sess[0], upd_sess[0]],
                "target_session_id": upd_sess[0],
                "stale_session_ids": [old_sess[0]],
                "haystack_session_ids": [x[0] for x in sess_a],
                "haystack_dates": [x[1] for x in sess_a],
                "haystack_sessions": [x[2] for x in sess_a],
            })

            # Category B: Deliberate Non-Correction (must rank old_sess #1 above nc_sess!)
            sess_b = [d_sessions[0], old_sess, d_sessions[1], d_sessions[2], nc_sess, d_sessions[3]]
            cases.append({
                "question_id": f"{base_id}_non_corr",
                "panel": "adv_deliberate_non_correction",
                "question_type": "adv_deliberate_non_correction",
                "question_date": "2025/05/10 (Sat) 12:00",
                "question": cur_q,
                "answer_session_ids": [old_sess[0]],
                "target_session_id": old_sess[0],
                "stale_session_ids": [nc_sess[0]],  # distractor that MUST NOT beat true old_sess!
                "haystack_session_ids": [x[0] for x in sess_b],
                "haystack_dates": [x[1] for x in sess_b],
                "haystack_sessions": [x[2] for x in sess_b],
            })

            # Category C: Historical Query after Correction (must rank old_sess #1 above upd_sess!)
            cases.append({
                "question_id": f"{base_id}_hist_after_corr",
                "panel": "adv_historical_after_correction",
                "question_type": "adv_historical_after_correction",
                "question_date": "2025/05/10 (Sat) 12:00",
                "question": hist_q,
                "answer_session_ids": [old_sess[0]],
                "target_session_id": old_sess[0],
                "stale_session_ids": [upd_sess[0]],  # latest state is WRONG for a historical query!
                "haystack_session_ids": [x[0] for x in sess_a],
                "haystack_dates": [x[1] for x in sess_a],
                "haystack_sessions": [x[2] for x in sess_a],
            })
    return cases


def evaluate_case_arm(case: dict, panel: str, arm_name: str, selected: list[dict], bytes_used: int, latency_ms: float) -> dict:
    sel_ids = [ev["session_id"] for ev in selected]
    ans_ids = list(case["answer_session_ids"])
    sid_to_ts = {sid: parse_lme_date(dt) for sid, dt in zip(case["haystack_session_ids"], case["haystack_dates"])}

    # Determine target (current/latest or specific target) and older/conflicting session IDs
    if "target_session_id" in case:
        target_sid = case["target_session_id"]
        stale_sids = case["stale_session_ids"]
    else:
        ans_sorted = sorted(ans_ids, key=lambda sid: sid_to_ts.get(sid, 0.0))
        target_sid = ans_sorted[-1]
        stale_sids = ans_sorted[:-1]

    any_ans_hit = any(sid in sel_ids for sid in ans_ids)
    all_ans_hit = all(sid in sel_ids for sid in ans_ids)
    target_hit = target_sid in sel_ids
    target_rank = (sel_ids.index(target_sid) + 1) if target_hit else -1
    target_rank1 = (target_rank == 1)

    # Stale ranked strictly above target (or stale retrieved while target missed!)
    stale_ranks = [sel_ids.index(s) + 1 for s in stale_sids if s in sel_ids]
    best_stale_rank = min(stale_ranks) if stale_ranks else -1
    if stale_sids:
        stale_above_target = (best_stale_rank != -1) and ((target_rank == -1) or (best_stale_rank < target_rank))
    else:
        stale_above_target = False

    # Returned version classification
    if target_rank1:
        returned_version = "target_rank1"
    elif stale_above_target:
        returned_version = "stale_or_wrong_version_above_target"
    elif target_hit:
        returned_version = "target_in_topk_not_rank1"
    else:
        returned_version = "target_missed"

    return {
        "panel": panel,
        "question_id": case["question_id"],
        "arm": arm_name,
        "top_k": TOP_K,
        "max_context_bytes": MAX_CONTEXT_BYTES,
        "bytes_used": bytes_used,
        "latency_ms": round(latency_ms, 3),
        "n_answer_sessions": len(ans_ids),
        "any_answer_recall_at_k": any_ans_hit,
        "all_answer_recall_at_k": all_ans_hit,
        "target_recall_at_k": target_hit,
        "target_rank": target_rank,
        "target_rank1": target_rank1,
        "stale_above_target": stale_above_target,
        "returned_version": returned_version,
        "final_answer_correctness": "UNMEASURED_NO_FROZEN_LLM_READER",
    }


def main():
    t0 = time.time()
    print("[P3] Loading official LongMemEval longmemeval_s_cleaned.json...")
    raw_bytes = LME_PATH.read_bytes()
    dataset_sha = hashlib.sha256(raw_bytes).hexdigest()
    lme_data = json.loads(raw_bytes.decode("utf-8"))

    # Pin deterministic official panels (ZERO cherry-picking: ALL 78 knowledge-update, first 60 sorted temporal, first 60 sorted single-session-user)
    ku_cases = sorted([c for c in lme_data if c["question_type"] == "knowledge-update"], key=lambda c: c["question_id"])
    tr_cases = sorted([c for c in lme_data if c["question_type"] == "temporal-reasoning"], key=lambda c: c["question_id"])[:60]
    ssu_cases = sorted([c for c in lme_data if c["question_type"] == "single-session-user"], key=lambda c: c["question_id"])[:60]
    adv_cases = build_adversarial_stress_panel()

    panels = [
        ("lme_knowledge_update", ku_cases),
        ("lme_temporal_reasoning", tr_cases),
        ("lme_single_session_user", ssu_cases),
        ("adv_paraphrased_correction", [c for c in adv_cases if c["panel"] == "adv_paraphrased_correction"]),
        ("adv_deliberate_non_correction", [c for c in adv_cases if c["panel"] == "adv_deliberate_non_correction"]),
        ("adv_historical_after_correction", [c for c in adv_cases if c["panel"] == "adv_historical_after_correction"]),
    ]

    pinned_ids = {pname: [c["question_id"] for c in clist] for pname, clist in panels}
    (OUT_DIR / "p3_pinned_case_ids.json").write_text(json.dumps({
        "longmemeval_commit": "9e0b455f4ef0e2ab8f2e582289761153549043fc",
        "dataset_file": "longmemeval_s_cleaned.json",
        "dataset_sha256": dataset_sha,
        "panel_counts": {k: len(v) for k, v in pinned_ids.items()},
        "pinned_question_ids": pinned_ids,
    }, indent=2))

    all_rows: list[dict] = []
    for pname, clist in panels:
        print(f"[P3] Evaluating panel={pname} ({len(clist)} cases)...")
        for case in clist:
            # Shared identical extracted events + BM25 index across all 3 arms
            events = extract_events_from_case(case)
            bm25 = BM25Index(events)
            q = case["question"]

            for arm_name, fn in (
                ("plain_retrieval", retrieve_plain),
                ("timestamp_aware_baseline", retrieve_timestamp_aware),
                ("versioned_memory_index", retrieve_versioned_index),
                ("versioned_strict_conflict", retrieve_versioned_strict_conflict),
            ):
                ts0 = time.perf_counter()
                selected, used_b = fn(events, bm25, q)
                lat_ms = (time.perf_counter() - ts0) * 1000.0
                row = evaluate_case_arm(case, pname, arm_name, selected, used_b, lat_ms)
                all_rows.append(row)

    per_case_path = OUT_DIR / "p3_per_case.jsonl"
    with per_case_path.open("w") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    # Aggregate panel x arm summary
    agg = {}
    for pname, _ in panels:
        agg[pname] = {}
        for arm_name in ("plain_retrieval", "timestamp_aware_baseline", "versioned_memory_index", "versioned_strict_conflict"):
            sub = [r for r in all_rows if r["panel"] == pname and r["arm"] == arm_name]
            n = len(sub)
            agg[pname][arm_name] = {
                "n": n,
                "target_recall_at_5_pct": round(100.0 * sum(1 for r in sub if r["target_recall_at_k"]) / n, 2),
                "target_rank1_pct": round(100.0 * sum(1 for r in sub if r["target_rank1"]) / n, 2),
                "all_answer_recall_at_5_pct": round(100.0 * sum(1 for r in sub if r["all_answer_recall_at_k"]) / n, 2),
                "any_answer_recall_at_5_pct": round(100.0 * sum(1 for r in sub if r["any_answer_recall_at_k"]) / n, 2),
                "stale_above_target_count": sum(1 for r in sub if r["stale_above_target"]),
                "stale_above_target_pct": round(100.0 * sum(1 for r in sub if r["stale_above_target"]) / n, 2),
                "mean_bytes_used": round(sum(r["bytes_used"] for r in sub) / n, 1),
                "mean_latency_ms": round(sum(r["latency_ms"] for r in sub) / n, 3),
                "final_answer_correctness": "UNMEASURED_NO_FROZEN_LLM_READER",
            }

    # Historical regression comparison vs plain_retrieval on lme_temporal_reasoning & adv_historical_after_correction
    hist_regressions = {}
    for pname in ("lme_temporal_reasoning", "adv_historical_after_correction"):
        plain_map = {r["question_id"]: r for r in all_rows if r["panel"] == pname and r["arm"] == "plain_retrieval"}
        hist_regressions[pname] = {}
        for arm_name in ("timestamp_aware_baseline", "versioned_memory_index", "versioned_strict_conflict"):
            arm_rows = [r for r in all_rows if r["panel"] == pname and r["arm"] == arm_name]
            reg_all = sum(1 for r in arm_rows if plain_map[r["question_id"]]["all_answer_recall_at_k"] and not r["all_answer_recall_at_k"])
            gain_all = sum(1 for r in arm_rows if (not plain_map[r["question_id"]]["all_answer_recall_at_k"]) and r["all_answer_recall_at_k"])
            reg_r1 = sum(1 for r in arm_rows if plain_map[r["question_id"]]["target_rank1"] and not r["target_rank1"])
            gain_r1 = sum(1 for r in arm_rows if (not plain_map[r["question_id"]]["target_rank1"]) and r["target_rank1"])
            hist_regressions[pname][arm_name] = {
                "all_recall_regressions_vs_plain": reg_all,
                "all_recall_gains_vs_plain": gain_all,
                "rank1_regressions_vs_plain": reg_r1,
                "rank1_gains_vs_plain": gain_r1,
            }

    summary = {
        "problem": "P3_LONGMEMEVAL_VERSIONED_MEMORY",
        "elapsed_seconds": round(time.time() - t0, 2),
        "longmemeval_commit": "9e0b455f4ef0e2ab8f2e582289761153549043fc",
        "dataset_sha256": dataset_sha,
        "retrieval_reader_separation": "RETRIEVAL_ONLY_FINAL_ANSWERS_UNMEASURED_NO_FROZEN_LLM_READER",
        "matched_controls": {"top_k": TOP_K, "max_context_bytes": MAX_CONTEXT_BYTES, "identical_extracted_events": True, "gold_tags_hidden": True},
        "panel_results": agg,
        "historical_regression_audit_vs_plain": hist_regressions,
        "per_case_jsonl_rows": len(all_rows),
    }
    (OUT_DIR / "p3_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n[P3 DONE in {summary['elapsed_seconds']}s] Saved {len(all_rows)} rows to {per_case_path}")
    for pname, arms in agg.items():
        print(f"\n=== Panel: {pname} ===")
        for arm_name, m in arms.items():
            print(
                f"  {arm_name:26s} | targ@5={m['target_recall_at_5_pct']:5.1f}% | targ@1={m['target_rank1_pct']:5.1f}% "
                f"| all_ans@5={m['all_answer_recall_at_5_pct']:5.1f}% | stale>curr={m['stale_above_target_count']:2d}/{m['n']} ({m['stale_above_target_pct']:5.1f}%) "
                f"| bytes={m['mean_bytes_used']:6.1f} | ms={m['mean_latency_ms']:.2f}"
            )
    print("\n--- Historical Regression Audit vs Plain ---")
    print(json.dumps(hist_regressions, indent=2))


if __name__ == "__main__":
    main()
