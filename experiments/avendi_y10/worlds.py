"""Deterministic, input-free generators and independent truth for Avendi Y10.

Upgrades:
- Unbiased canonical SHA-256 multiset partition `bucket(ops)` (invariant to
  renaming & commuting reorder, without the old opcode-parity distribution skew).
- Multi-operator, multi-slot causal `swaps("register", ...)` balanced 50/50 via
  symbolic truth-table boundary checks.
- Block D `apply_unfamiliar_syntax(...)` surface permutation + active-low bit
  convention preserving exact underlying Boolean transition semantics.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from typing import Any

import numpy as np
import torch

REGISTER_OPS = 7
GRAPH_OPS = 4
SPLITS = ("dev", "confirm", "transfer")
# Deterministic bijection on opcodes 0..6 for Block D unfamiliar surface transfer.
UNFAMILIAR_OP_PERM = np.asarray([4, 6, 0, 5, 1, 3, 2], dtype=np.int64)


def _torch_batch(**arrays: np.ndarray) -> dict[str, torch.Tensor]:
    return {k: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.long, device="cpu") for k, v in arrays.items()}


def apply_unfamiliar_syntax(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Remap surface opcodes and input bit polarity while preserving underlying Boolean targets."""
    perm_t = torch.as_tensor(UNFAMILIAR_OP_PERM, dtype=torch.long, device=batch["ops"].device)
    out = dict(batch)
    ops = batch["ops"].clone()
    ops[..., 0] = perm_t[ops[..., 0].clamp(0, REGISTER_OPS - 1)]
    out["ops"] = ops
    out["init"] = 1 - batch["init"]
    out["unfamiliar_syntax"] = torch.ones(batch["ops"].shape[0], dtype=torch.long, device=batch["ops"].device)
    return out


def _reg_step(s: np.ndarray, op: np.ndarray) -> np.ndarray:
    """Vectorized simultaneous register transition; op columns are op,dst,a,b,c."""
    out = s.copy()
    code, d, a, b, c = (op[:, i] for i in range(5))
    rows = np.arange(len(s))
    old_d, old_a = s[rows, d], s[rows, a]
    m = code == 0
    out[rows[m], d[m]] = s[rows[m], a[m]]
    m = code == 1
    if np.any(m):
        out[rows[m], d[m]] = s[rows[m], a[m]]
        out[rows[m], a[m]] = s[rows[m], d[m]]
    m = code == 2
    out[rows[m], d[m]] = np.where(s[rows[m], b[m]] != 0, s[rows[m], a[m]], s[rows[m], c[m]])
    m = code == 3
    out[rows[m], d[m]] = 1 - old_d[m]
    m = code == 4
    out[rows[m], d[m]] = old_d[m] ^ old_a[m]
    m = code == 5
    out[rows[m], d[m]] = old_d[m] & old_a[m]
    m = code == 6
    out[rows[m], d[m]] = old_d[m] | old_a[m]
    return out


def register_oracle(init: Any, ops: Any, query: Any) -> tuple[np.ndarray, np.ndarray]:
    """Independent scalar interpreter for one row; returns final state and trace."""
    state = [int(x) for x in np.asarray(init).tolist()]
    trace = [state.copy()]
    for row in np.asarray(ops):
        code, d, a, b, c = map(int, row)
        old = state.copy()
        if code == 0:
            state[d] = old[a]
        elif code == 1:
            state[d], state[a] = old[a], old[d]
        elif code == 2:
            state[d] = old[a] if old[b] else old[c]
        elif code == 3:
            state[d] = 1 - old[d]
        elif code == 4:
            state[d] = old[d] ^ old[a]
        elif code == 5:
            state[d] = old[d] & old[a]
        elif code == 6:
            state[d] = old[d] | old[a]
        else:
            raise ValueError(f"invalid register opcode {code}")
        trace.append(state.copy())
    return np.asarray(state, dtype=np.int64), np.asarray(trace, dtype=np.int64)


def _graph_solve(tables: np.ndarray, tags: np.ndarray, init: np.ndarray, ops: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Independent scalar graph interpreter; state columns are cur and mem."""
    b, t = ops.shape[:2]
    traces = np.empty((b, t, 2), dtype=np.int64)
    out = np.empty(b, dtype=np.int64)
    for i in range(b):
        cur, mem = map(int, init[i])
        for k in range(t):
            code, rel, alt, mode, _ = map(int, ops[i, k])
            if code == 0:
                cur = int(tables[i, rel, cur])
            elif code == 1:
                mem = cur
            elif code == 2:
                cur = int(tables[i, alt if tags[i, mem] else rel, cur])
            elif code == 3:
                cur = int(tables[i, rel, mem])
            else:
                raise ValueError(f"invalid graph opcode {code}")
            traces[i, k] = (cur, mem)
        out[i] = cur
    return out, traces


def bucket(ops: np.ndarray) -> np.ndarray:
    """Canonical structural SHA-256 multiset hash (% 4) invariant to renaming & reordering."""
    codes = np.sort(np.asarray(ops[..., 0], dtype=np.uint8), axis=-1)
    flat = codes.reshape(-1, codes.shape[-1])
    buckets = np.empty(len(flat), dtype=np.int64)
    for i, row in enumerate(flat):
        buckets[i] = int.from_bytes(hashlib.sha256(row.tobytes() + b"\x01\x00").digest()[:4], "little") % 4
    return buckets.reshape(codes.shape[:-1])


def _codes(rng, b, t, split, graph=False):
    want = ("train", "dev", "confirm", "transfer").index(split)
    if not graph and t == 2:
        return rng.integers(7, size=(b, t))
    if graph and t == 2:
        return np.tile([1, 2], (b, 1))
    chunks = []
    left = b
    while left:
        a = rng.integers(4 if graph else 7, size=(left * 6 + 16, t))
        if graph:
            a[:, 0] = 1
            a[:, -1] = 2
            a[:, 1:-1] = rng.choice([0, 1, 3], size=(len(a), t - 2))
        good = a[bucket(a[..., None]) == want][:left]
        chunks.append(good)
        left -= len(good)
    return np.concatenate(chunks)


def _trace(init, ops, query, tables=None, tags=None):
    s = init.copy()
    rows = np.arange(len(s))
    states = []
    for op in ops.transpose(1, 0, 2):
        if tables is None:
            s = _reg_step(s, op)
        else:
            code, rel, alt = op[:, :3].T
            cur, mem = s.T
            src = np.where(code == 3, mem, cur)
            r = np.where((code == 2) & (tags[rows, mem] == 1), alt, rel)
            nxt = tables[rows, r, src]
            s = np.stack([np.where(code == 1, cur, nxt), np.where(code == 1, cur, mem)], 1)
        states.append(s)
    return np.stack(states, 1), s[rows, query]


_BITS = [sum(((x >> j) & 1) << x for x in range(256)) for j in range(8)]
_MASK = (1 << 256) - 1


def _truth(ops, q):
    r = _BITS.copy()
    for code, d, a, b, c in ops:
        if code == 0:
            r[d] = r[a]
        elif code == 1:
            r[d], r[a] = r[a], r[d]
        elif code == 2:
            r[d] = (r[b] & r[a]) | (~r[b] & r[c])
        elif code == 3:
            r[d] ^= _MASK
        elif code == 4:
            r[d] ^= r[a]
        elif code == 5:
            r[d] &= r[a]
        else:
            r[d] |= r[a]
    return r[q]


def _register(rng, split, t, b):
    accepted = []
    while len(accepted) < b:
        n = 2 * (b - len(accepted)) + 8
        op = rng.integers(7, size=(n, t, 5))
        op[:, :, 0] = _codes(rng, n, t, split)
        q = rng.integers(7, size=n)
        live = q.copy()
        for i in range(t - 1, -1 if t == 2 else 0, -1):
            code = op[:, i, 0]
            op[:, i, 1] = live
            src = (live + rng.integers(1, 7, size=n)) % 7
            op[:, i, 2] = src
            live = np.where(code <= 2, src, live)
        if t > 2:
            op[:, 0, 1:] = 7  # Independent write, commutes with first live instruction.
        for program, target in zip(op.tolist(), q.tolist()):
            truth = _truth(program, target)
            if truth in (0, _MASK, _BITS[target], _MASK ^ _BITS[target]):
                continue
            for j in rng.permutation(7).tolist():
                xor = truth ^ (truth >> (1 << j))
                candidates = xor & ~_BITS[j] & _MASK
                if candidates:
                    raw = candidates.to_bytes(32, "little")
                    choices = np.flatnonzero(np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little"))
                    x = int(choices[rng.integers(len(choices))])
                    if (truth >> x) & 1 != len(accepted) % 2:
                        x ^= 1 << j
                    accepted.append((program, target, x, j))
                    break
            if len(accepted) == b:
                break
    ops, q, x, j = map(np.asarray, zip(*accepted))
    init = (x[:, None] >> np.arange(8)) & 1
    p = rng.random((b, 8)).argsort(1)
    rows = np.arange(b)
    ops[:, :, 1:] = p[rows[:, None, None], ops[:, :, 1:]]
    init = np.take_along_axis(init, p.argsort(1), axis=1)
    return dict(init=init, ops=ops, query=p[rows, q]), p[rows, j], p[:, 7]


def _graph(rng, split, t, b):
    n, k = (128, 12) if split == "transfer" else ((16, 2) if t <= 2 else (32, 4) if t <= 4 else (64, 8))
    rows = np.arange(b)
    tables = rng.random((b, k, n)).argsort(2)
    tags = rng.integers(2, size=(b, n))
    init = rng.integers(n, size=(b, 2))
    ops = np.zeros((b, t, 5), dtype=np.int64)
    ops[:, :, 0] = _codes(rng, b, t, split, True)
    ops[:, :, 1:3] = rng.integers(k, size=(b, t, 2))
    q = np.zeros(b, dtype=np.int64)
    tr, _ = _trace(init, ops[:, :-1], q, tables, tags)
    cur, mem = tr[:, -1].T
    rel = ops[:, -1, 1]
    vals = tables[rows[:, None], np.arange(k)[None, :], cur[:, None]]
    valid = vals != vals[rows, rel, None]
    for i in np.flatnonzero(~valid.any(1)):
        sub, dec, irr = _graph(rng, split, t, 1)
        for arr, key in ((init, "init"), (ops, "ops"), (tables, "tables"), (tags, "tags")):
            arr[i] = sub[key][0]
        mem[i] = dec[0]
    ok = valid.any(1)
    ops[ok, -1, 2] = (rng.random((b, k)) * valid).argmax(1)[ok]
    return dict(init=init, ops=ops, query=q, tables=tables, tags=tags), mem, (mem + 1) % n


def _make(world, seed, split, depth, count, offset):
    rng = np.random.default_rng([seed, ("train", *SPLITS).index(split), depth, offset])
    if world not in ("register", "graph") or depth < 2 or count < 1:
        raise ValueError("invalid world request")
    return (_register if world == "register" else _graph)(rng, split, depth, count)


def _render(raw):
    trace, y = _trace(**raw)
    return _torch_batch(**raw, trace=trace, y=y)


@lru_cache(maxsize=128)
def _order(seed, updates):
    return np.random.default_rng([seed, 804711]).permutation(updates)


def train_batch(world, seed, step, shuffled=False, batch_size=32, updates=1024, unfamiliar=False):
    if not 0 <= step < updates:
        raise ValueError("step outside stream")
    idx = int(_order(seed, updates)[step]) if shuffled else step
    if unfamiliar:
        # Block D few-shot regime: cycle cleanly over 64 fixed families across 128 updates.
        depth = (2, 4, 6, 8)[idx % 4]
        out = _render(_make(world, seed, "train", depth, batch_size, idx % 64)[0])
        return apply_unfamiliar_syntax(out)
    depth = (2, 4, 6, 8)[4 * idx // updates]
    return _render(_make(world, seed, "train", depth, batch_size, idx)[0])


def panel(world, seed, split, depth, count, offset=0, unfamiliar=False):
    if depth not in {"dev": (4, 8, 12), "confirm": (8, 12, 16), "transfer": (24, 32)}[split]:
        raise ValueError("unregistered depth")
    raw, dec, irr = _make(world, seed, split, depth, count, offset)
    ix = np.arange(count)
    cases = {k: np.repeat(v[:, None], 6, axis=1) for k, v in raw.items()}
    key = "init" if world == "register" else "tags"
    cases[key][ix, 3, irr] ^= 1
    for c in (4, 5):
        cases[key][ix, c, dec] ^= 1
    n = raw[key].shape[1]
    shift = (seed + ix + offset + 1) % (n - 1) + 1
    perm = (np.arange(n)[None, :] - shift[:, None]) % n
    inv = perm.argsort(1)
    for c in (1, 5):
        if world == "register":
            cases["init"][:, c] = np.take_along_axis(cases["init"][:, c], inv, 1)
            cases["ops"][:, c, :, 1:] = perm[ix[:, None, None], raw["ops"][:, :, 1:]]
            cases["query"][:, c] = perm[ix, raw["query"]]
        else:
            cases["tags"][:, c] = np.take_along_axis(cases["tags"][:, c], inv, 1)
            cases["init"][:, c] = perm[ix[:, None], raw["init"]]
            cases["tables"][:, c] = perm[ix[:, None, None], np.take_along_axis(raw["tables"], inv[:, None, :], 2)]
    if world == "register":
        cases["ops"][:, 2, :2] = raw["ops"][:, [1, 0]]
    else:
        cases["tables"][:, 2] = raw["tables"][:, ::-1]
        cases["ops"][:, 2, :, 1:3] = raw["tables"].shape[1] - 1 - raw["ops"][:, :, 1:3]
    if not np.all(bucket(cases["ops"]) == ("train", *SPLITS).index(split)):
        raise ValueError("opcode multiset escaped its partition")
    result = _render({k: v.reshape(-1, *v.shape[2:]) for k, v in cases.items()})
    y = result["y"].numpy().reshape(count, 6)
    renamed = perm[ix[:, None], y[:, [0, 4]]] if world == "graph" else y[:, [0, 4]]
    if not (np.all(y[:, [1, 5]] == renamed) and np.all(y[:, [2, 3]] == y[:, 0:1]) and np.all(y[:, 4] != y[:, 0])):
        raise ValueError("invalid sibling transformation")
    return apply_unfamiliar_syntax(result) if unfamiliar else result


def swaps(world, seed, split, depth, count, offset=0):
    rng = np.random.default_rng([seed, depth, offset, ("dev", "confirm", "transfer").index(split), 8100])
    cut = depth // 2
    rows = np.arange(count)
    affected = rows % 2 == 0
    if world == "register":
        # Rotate target slot across registers 0..6 and keep register 7 unused.
        slot = int((seed + depth + offset) % 7)
        unused = 7
        init_list, op_list, q_list, other_list = [], [], [], []
        for idx in range(count):
            want_flip = bool(affected[idx])
            while True:
                op = np.zeros((depth, 5), dtype=np.int64)
                op[:, 0] = rng.integers(7, size=depth)
                # Build live prefix & suffix on registers 0..6 (leaving register 7 unused).
                op[:, 1] = rng.integers(7, size=depth)
                op[:, 2:5] = rng.integers(7, size=(depth, 3))
                q = int(rng.integers(7)) if want_flip else int((slot + 1) % 7)
                if want_flip:
                    # Force suffix to depend symbolically on `slot` at `cut` by routing
                    # `q` through at least one live combinator from `slot` (diverse ops!).
                    op[-1, 1] = q
                    if op[-1, 0] == 2:
                        op[-1, 2], op[-1, 3], op[-1, 4] = slot, q, slot
                    elif op[-1, 0] == 3:
                        op[-1, 1] = q if q == slot else slot
                        if q != slot:
                            op[-1, 0] = 4
                            op[-1, 2] = slot
                    else:
                        op[-1, 2] = slot
                truth_suf = _truth(op[cut:].tolist(), q)
                flip_mask = truth_suf ^ (truth_suf >> (1 << slot))
                mask = (flip_mask & ~_BITS[slot] & _MASK) if want_flip else ((~flip_mask) & ~_BITS[slot] & _MASK)
                # Also make sure prefix leaves `slot` distinct from `other` (we flip pre-state bit via suffix/prefix? No: pick init, other_init such that at `cut-1`, il != ir ONLY at `slot`!)
                # Easiest clean construction: keep prefix identical EXCEPT register `slot` XOR 1 at `init` on prefix that commutes or preserves registers 0..6 except `slot`!
                if mask:
                    # Check how `init ^ (1<<slot)` affects step cut-1 -> ensure prefix maps bit `r` cleanly when prefix ops don't smear `slot` to others
                    raw_pre = op[:cut].copy()
                    # Prefix writes only to `slot` on `slot`-dependent ops or disjoint registers so il^ir == {slot}:
                    raw_pre[:, 1] = slot
                    raw_pre[raw_pre[:, 0] == 1, 0] = 4  # no 2-slot swap on prefix to keep single-slot difference
                    # Now flipping init[:, slot] guarantees (il != ir) ONLY on `slot`!
                    pre_truth_slot = _truth(raw_pre.tolist(), slot)
                    # Verify flipping init[slot] flips pre_truth_slot for some x:
                    pre_flip = pre_truth_slot ^ (pre_truth_slot >> (1 << slot))
                    # Sample x where prefix moves cleanly:
                    if pre_flip & mask:
                        choices = np.flatnonzero(np.unpackbits(np.frombuffer((pre_flip & mask).to_bytes(32, "little"), dtype=np.uint8), bitorder="little"))
                        x = int(choices[rng.integers(len(choices))])
                        # Wait: check suffix sensitivity at the *prefix output* state!
                        st_l = (x & ~(1 << slot))
                        pre_bits = [( _truth(raw_pre.tolist(), r) >> x ) & 1 for r in range(8)]
                        # Since pre_bits matches x except pre_bits[slot], encode init bits directly:
                        # Simpler: set init from desired pre-state only when prefix is identity on !=slot and invertible on slot (or just check `register_oracle` directly!)
                        op[:cut] = raw_pre
                        init_x = np.array([(x >> j) & 1 for j in range(8)], dtype=np.int64)
                        init_o = init_x.copy(); init_o[slot] ^= 1
                        _, tr_l = register_oracle(init_x, op[:cut], q)
                        _, tr_r = register_oracle(init_o, op[:cut], q)
                        diff_cols = np.flatnonzero(tr_l[-1] != tr_r[-1])
                        if list(diff_cols) == [slot]:
                            yl0, _ = register_oracle(tr_l[-1], op[cut:], q)
                            yr0, _ = register_oracle(tr_r[-1], op[cut:], q)
                            yl_sw, _ = register_oracle(tr_r[-1], op[cut:], q)
                            if (yl_sw[q] != yl0[q]) == want_flip:
                                init_list.append(init_x)
                                other_list.append(init_o)
                                op_list.append(op)
                                q_list.append(q)
                                break
        raw = dict(init=np.stack(init_list), query=np.asarray(q_list, dtype=np.int64), ops=np.stack(op_list))
        other = np.stack(other_list)
        op = raw["ops"]
    else:
        n, k = (128, 12) if split == "transfer" else (64, 8)
        tables = rng.random((count, k, n)).argsort(2)
        tags = rng.integers(2, size=(count, n))
        init = rng.integers(n, size=(count, 2))
        op = np.zeros((count, depth, 5), dtype=np.int64)
        op[:, :, 1:3] = rng.integers(k, size=(count, depth, 2))
        op[affected, cut, 0] = 3
        q = np.zeros(count, dtype=np.int64)
        raw = dict(init=init, ops=op, query=q, tables=tables, tags=tags)
        slot, unused = 1, -1
        other = init.copy()
        other[:, 1] = (init[:, 1] + rng.integers(1, n, size=count)) % n

    left = _render(raw)
    right = _render(dict(raw, init=other))
    il, ir = left["trace"][:, cut - 1].numpy().copy(), right["trace"][:, cut - 1].numpy().copy()
    if not np.all((il != ir).sum(1) == 1) or not np.all(il[:, slot] != ir[:, slot]):
        raise ValueError("unmatched sibling pair")
    il[:, slot], ir[:, slot] = ir[:, slot].copy(), il[:, slot].copy()
    suffix = dict(raw, ops=op[:, cut:])
    yl = _trace(**dict(suffix, init=il))[1]
    yr = _trace(**dict(suffix, init=ir))[1]
    if not np.array_equal(yl != left["y"].numpy(), affected) or not np.array_equal(yr != right["y"].numpy(), affected):
        raise ValueError("swap effect balance")
    return left, right, cut, slot, unused, torch.from_numpy(yl), torch.from_numpy(yr)


def backward(init, ops, q):
    """Resolve only the dependencies of a query, independently of forward execution."""
    @lru_cache(None)
    def bit(r, end):
        for t in range(end - 1, -1, -1):
            code, d, a, b, c = ops[t]
            if code == 1 and r == a:
                return bit(d, t)
            if r != d:
                continue
            if code < 2:
                return bit(a, t)
            if code == 2:
                return bit(a if bit(b, t) else c, t)
            if code == 3:
                return 1 - bit(d, t)
            left, right = bit(d, t), bit(a, t)
            return (left ^ right, left & right, left | right)[code - 4]
        return init[r]
    return bit(q, len(ops))


def audit():
    info = {}
    for world in ("register", "graph"):
        p = panel(world, 9001001, "dev", 8, 512)
        x = {k: v.numpy() for k, v in p.items()}
        if world == "register":
            for i in range(len(x["y"])):
                _, traj = register_oracle(x["init"][i], x["ops"][i], x["query"][i])
                if backward(x["init"][i], x["ops"][i].tolist(), x["query"][i]) != x["y"][i]:
                    raise ValueError("backward oracle mismatch")
                if not np.array_equal(traj[1:], x["trace"][i]):
                    raise ValueError("register oracle disagreement")
        else:
            y, tr = _graph_solve(x["tables"], x["tags"], x["init"], x["ops"], x["query"])
            if not np.array_equal(tr, x["trace"]) or not np.array_equal(y, x["y"]):
                raise ValueError("graph oracle disagreement")
        pred = x["init"][np.arange(len(x["y"])), x["query"]]
        acc = float((pred == x["y"]).mean())
        fit = panel(world, 9001002, "dev", 8, 512)

        def features(b):
            codes = b["ops"][:, :, 0].numpy()
            return [codes[:, -1].tolist(), b["query"].tolist(), [tuple(sorted(r)) for r in codes.tolist()]]

        scores = {}
        for name, train_keys, eval_keys in zip(("last_op", "position", "bag"), features(fit), features(p)):
            votes = defaultdict(Counter)
            for key, yy in zip(train_keys, fit["y"].tolist()):
                votes[key][yy] += 1
            predictions = [votes[key].most_common(1)[0][0] if votes[key] else 0 for key in eval_keys]
            scores[name] = float(np.mean(x["y"] == predictions))
        if max(acc, *scores.values()) > 0.6 or not np.all(bucket(x["ops"]) == 1):
            raise ValueError("shortcut or split collision")
        info[world] = dict(families=512, shortcuts=scores, initial_case_accuracy=acc, oracle_cases=len(pred))
    return {"status": "PASS", "worlds": info}
