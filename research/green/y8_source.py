"""Extract the exact pinned Y8B independent-head step into a minimal shim."""
import ast
import subprocess
from pathlib import Path

PIN='2ee42f3744169725c7a7cc15c413cfc2e2841230'
SOURCE='experiments/avendi_y8b/architectures.py'

def install(dst):
    raw=subprocess.check_output(['git','show',f'{PIN}:{SOURCE}'])
    source=raw.decode('utf-8')
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='IndependentHeads')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_step')
    body=ast.get_source_segment(source,method)
    out='''"""Pinned Y8B IndependentHeads._step with minimal categorical base scaffold.\n\nThe _step body is extracted unchanged; unrelated Y4/Y6/Y7 executor components\nare not included. This is a donor-method integration, not the full executor.\n"""\nimport math\nimport torch\nfrom torch import nn\n\nclass IndependentHeads(nn.Module):\n    excluded_head = None\n    def __init__(self, width, vocab_size):\n        super().__init__()\n        self.width=width\n        self.vocab_size=vocab_size\n        self.emb=nn.Embedding(vocab_size+1,width)\n        self.q_proj=nn.Linear(width,width,bias=False)\n        self.k_proj=nn.Linear(width,width,bias=False)\n        self.head_gain=nn.Parameter(1.0+0.05*torch.randn(4,width))\n    def _state_emb(self,cur):\n        return cur @ self.emb.weight[:self.vocab_size]\n    def _to_logits(self,state):\n        return torch.log(state.float().clamp_min(1e-7))\n\n'''
    out+='    '+body.replace('\n','\n    ')+'\n'
    target=Path(dst)/'y8_donor.py'; target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(out,encoding='utf-8')
    return str(target)
