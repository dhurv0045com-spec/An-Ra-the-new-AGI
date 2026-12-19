"""Build the isolated historical X6 runtime closure for notebook packaging.
Requires the pinned Git object at packaging time. Returned files are portable.
"""
import ast
import re
import subprocess
from pathlib import Path

REV = "b5f8426a80d90189fe16d663615019a61ae0f697"
ROOT = Path(__file__).resolve().parents[3]

def _git(path):
    return subprocess.check_output(["git","show",f"{REV}:{path}"],cwd=ROOT).decode("utf-8-sig")

def sources():
    paths = [
        "experiments/x4/models.py", "experiments/x6/tasks.py", "experiments/x6/objectives.py",
        "anra_v5/elendril/codec.py", "anra_v5/elendril/representation.py",
        "anra_v5/elendril/v6_registry.py", "anra_v5/elendril/v8/contracts.py",
        "anra_v5/elendril/v8x/contracts.py", "v5_contracts/model_spec.py",
        "v5_checkpointing.py",
        *["v5_model/"+n+".py" for n in ("core","attention","block","config","embedding","initialize")],
    ]
    data = {p:_git(p) for p in paths}
    # The registry's supplemental experiment descriptions are unused by the
    # model profile constructor. Avoid importing their unrelated data stack.
    p = "anra_v5/elendril/v6_registry.py"
    data[p] = data[p].replace(
        "from .v6_supplement import SPECS as SUPPLEMENTAL_EXPERIMENTS",
        "SUPPLEMENTAL_EXPERIMENTS = ()")
    # Only the action vocabulary is imported from the large X1 generator.
    p = "experiments/x4/models.py"
    data[p] = data[p].replace("from anra_v5.elendril.v8x.data import ACTION_19_LABELS",
                              "from anra_v5.elendril.v8x.contracts import ACTION_19_LABELS")
    data["experiments/x4/battery.py"] = "def infer_x4_generation_bound(prompt):\n    return 40\n"
    data["experiments/x6/tasks.py"] = data["experiments/x6/tasks.py"].replace(
        "from anra_v5.palantiri import", "from x6vend.canon import")
    data["experiments/x6/objectives.py"] = data["experiments/x6/objectives.py"].replace(
        "from .models import", "from x6vend.experiments.x4.models import")
    design = _git("anra_v5/planthir/design.py")
    tree = ast.parse(design)
    names = {"_canon_bytes","canonical_graph_isomorphism_hash","_parse_horn_atom",
             "canonical_horn_clause_hash","canonical_ast_hash"}
    chunks = []
    for node in tree.body:
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name in names:
            chunks.append(ast.get_source_segment(design,node))
    data["canon.py"] = ("from __future__ import annotations\nfrom hashlib import sha256\n"
                         "from typing import Any, Mapping, Sequence\nimport json,re\n"
                         "_ATOM_STR_RE = re.compile(r'^\\s*([^\\s(]+)\\s*\\((.*)\\)\\s*$')\n"
                         "_DEFAULT_ALPHA_KEYS = ('var','entity','symbol','name','node','person')\n"
                         + "\n\n".join(chunks)+"\n")
    state = (ROOT/"anra/core/hexcore_state.py").read_text(encoding="utf-8-sig")
    node = next(n for n in ast.parse(state).body if isinstance(n,ast.ClassDef) and n.name=="ARCTStateBlock")
    dual = next(n for n in ast.parse(state).body if isinstance(n,ast.ClassDef) and n.name=="DualFiberStateBlock")
    methods = [n for n in dual.body if isinstance(n,ast.FunctionDef) and n.name in
               ("_project_col_simplex","_project_col_delta_plus")]
    import textwrap
    projection = "class DualFiberStateBlock:\n" + "".join(
        "    @staticmethod\n" + textwrap.indent(ast.get_source_segment(state,n), "    ") + "\n"
        for n in methods)
    data["arct.py"] = ("from __future__ import annotations\nimport math\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n"
                       + projection + "\n" + ast.get_source_segment(state,node)+"\n")
    roots = ("anra_v5","experiments","v5_contracts","v5_model","v5_checkpointing")
    out = {"x6vend/__init__.py":b""}
    for p,src in data.items():
        for root in roots:
            src = re.sub(r"(?m)^(\s*from )"+root+r"(?=[.\s])",r"\g<1>x6vend."+root,src)
            src = re.sub(r"(?m)^(\s*import )"+root+r"(?=[.\s,]|$)",r"\g<1>x6vend."+root,src)
        dest = "x6vend/"+p
        out[dest] = src.encode("utf-8")
        parts = dest.split("/")[:-1]
        for i in range(1,len(parts)+1):
            out.setdefault("/".join(parts[:i])+"/__init__.py",b"")
    return out
