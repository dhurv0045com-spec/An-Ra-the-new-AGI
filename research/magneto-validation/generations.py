"""Finite replay and independent Gen C probes. Run with Python 3.11+ and CPU PyTorch."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent


def replay(version):
    source, = RESEARCH.glob(f"gen_c_v{version}*/proof_gen_c_v{version}_theorems.py")
    original = json.loads(source.with_suffix(".json").read_bytes())
    with tempfile.TemporaryDirectory() as work:
        copy = Path(shutil.copy(source, work))
        subprocess.run([sys.executable, "-I", "-X", "utf8", str(copy)], cwd=work,
                       timeout=60, check=True, stdout=subprocess.PIPE)
        actual = json.loads(copy.with_suffix(".json").read_bytes())
    results = next(actual[key] for key in ("proofs","theorems","results") if key in actual)
    return {"source": source.relative_to(RESEARCH).as_posix(),
            "source_sha256": sha256(source.read_bytes()).hexdigest(),
            "cases": len(results), "matches_saved_json": actual == original,
            "all_verified_by_author_checks": actual["all_verified"]}


def operator_audit():
    # Exhaust the 4^4 deterministic maps. Composition T^2 and T^3 can coincide
    # even for different singular T. A known bijective left factor is invertible.
    def compose(f, g):
        return tuple(f[i] for i in g)
    maps = list(product(range(4), repeat=4))
    catalyst = (1,2,3,0)
    def count(items):
        keys = list(items)
        counts = Counter(keys)
        return {"distinct_observations": len(counts), "largest_fiber": max(counts.values()),
                "uniquely_identified_maps": sum(n == 1 for n in counts.values())}
    def powers(f):
        second = compose(f,f)
        return second, compose(f,second)
    return {"maps":len(maps), "all_powers_2_3":count(map(powers,maps)),
            "permutation_powers_2_3":count(powers(f) for f in maps if len(set(f))==4),
            "square_only":count(compose(f,f) for f in maps),
            "known_bijection_after_map":count(compose(catalyst,f) for f in maps),
            "known_bijection_before_map":count(compose(f,catalyst) for f in maps),
            "singular_after_map":count(compose((0,0,2,3),f) for f in maps)}


def stress():
    sys.path.insert(0, str(RESEARCH/"gen_c_v10_nextgen"))
    sys.path.insert(0,str(RESEARCH/"gen_c_v9_nonmarkovian_semigroup"))
    import torch
    from hexcore_replication_ledger import effective_sample_size_cluster
    from hexcore_muon_v4 import spectral_norm_power_iter
    from hexblock_v8 import HexBlockV8, HexBlockV8Config, FastDeltaKVMemory
    from verify_gen_c_v10_all_gates import (verify_g1_hexblock_v8,
        verify_g3_fast_delta_kv_memory, verify_g4_multilayer_sfpe, verify_g6_curator_v3)
    torch.manual_seed(73)
    torch.set_num_threads(1)
    config = HexBlockV8Config(d_model=16,n_heads=4,n_kv_heads=2,d_state=8)
    block = HexBlockV8(config).double()
    x = torch.randn(2,17,16,dtype=torch.float64)
    probe = torch.randn_like(x)
    gate = {}
    for bias in (0.0,0.5):
        block.zero_grad()
        with torch.no_grad():
            block.state_gate.bias.fill_(bias)
        on = block(x)
        off = block(x,disable_state_transport=True)
        (on*probe).sum().backward()
        gate[str(bias)] = {"max_output_delta": float((on-off).abs().max().detach()),
            "gate_gradient": float(block.state_gate.weight.grad.norm()),
            "scan_gradient": sum(float(p.grad.norm()) for p in block.state_scan.parameters() if p.grad is not None)}
    memory = FastDeltaKVMemory(1,1).double()
    with torch.no_grad():
        memory.qkv.weight.fill_(1)
        memory.out_proj.weight.fill_(1)
        memory.gates.weight.zero_()
        memory.gates.bias.zero_()
        memory.erase_gate.weight.zero_()
        memory.erase_gate.bias.zero_()
        stream = torch.ones(1,65,1,dtype=torch.float64)
        memory.chunk_size = 1
        sequential = memory(stream)
        errors = {}
        for n in (8,16,19,20,24,32,64):
            memory.chunk_size = n
            delta = (memory(stream)-sequential).abs().flatten()
            errors[n] = {"max_error": float(delta.max()), "position": int(delta.argmax())+1}
    matrices = [[[1.,-1.],[-1.,1.]], [[1.25,-.75],[-.75,1.25]], [[2.,0.],[0.,.5]]]
    norms = [{"matrix":W, "power_estimate":spectral_norm_power_iter(W,25),
              "svd_norm":float(torch.linalg.matrix_norm(torch.tensor(W,dtype=torch.float64),ord=2))}
             for W in matrices]
    replication = {str(rho):effective_sample_size_cluster([2,2,2],rho) for rho in (0,.5,1)}
    return {"power_iteration":norms, "paired_repeats_effective_n":replication,
            "torch":str(torch.__version__), "torch_gate": gate,
            "torch_chunk_vs_single":errors,
            "reference_gates":[fn() for fn in (verify_g1_hexblock_v8,verify_g3_fast_delta_kv_memory,
                                               verify_g4_multilayer_sfpe,verify_g6_curator_v3)]}


if __name__=="__main__":
    result={"replays":[replay(v) for v in range(3,10)],"operator_audit":operator_audit(),
            "v10":stress()}
    HERE.joinpath("generations.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
