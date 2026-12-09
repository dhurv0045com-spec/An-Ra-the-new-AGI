"""Emit and byte-check the Y8B notebook and independent original-source Y8 continuation."""
import argparse
import ast
import json
from pathlib import Path
from anra_v5.palantiri import build_pinned_kaggle_notebook
from .campaign import REPO, notebook
from .intake import Y8_SOURCE, Y8_FULL,Y7_FULL


def notebooks(commit):
    legacy='python -m experiments.avendi_y8.campaign'
    continuation=build_pinned_kaggle_notebook(source_commit=Y8_SOURCE,title='Avendi Y8 historical continuation',
        repo_url=REPO,repo_dir='/kaggle/working/y8-historical-source',owner_authorized=True,
        session_minutes=660,require_dual_gpu=True,mirror_outputs_to_working=True,emit_file_links=True,
        discover_kaggle_inputs=(Y8_FULL,Y7_FULL),
        inventory_command=legacy+' --inventory',preflight_commands=(legacy+' --preflight --device cuda:0',
             legacy+' --preflight --device cuda:1'),
        launch_command=legacy+' --minutes 660 --root /kaggle/working/y8-history --output /kaggle/working')
    # Refuse a fresh historical campaign if the exact resume archive was inadvertently omitted.
    cells=continuation['cells']
    guard=["from pathlib import Path\n","import json, zipfile\n",
           "matches=list(Path('/kaggle/input').rglob('AVENDI_Y8_FULL.zip'))\n",
           "if len(matches)!=1: raise RuntimeError('Attach exactly one Y8 FULL to resume.')\n",
           "with zipfile.ZipFile(matches[0]) as z: prior=json.loads(z.read('CAMPAIGN.json'))\n",
           f"if prior['source']!={Y8_SOURCE!r} or prior['registered']!=327: raise RuntimeError('Wrong historical lineage')\n",
           "if not list(Path('/kaggle/input').rglob('AVENDI_Y7_Y4_Y5_FULL.zip')): raise RuntimeError('Attach the Y7 donor FULL')\n"]
    cells.insert(1,dict(cell_type='code',execution_count=None,metadata={},outputs=[],source=guard))
    return {'AVENDI_V8_Y8B_T4X2.ipynb':notebook(commit),
            'AVENDI_Y8_HISTORICAL_CONTINUATION.ipynb':continuation}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('commit')
    p.add_argument('--directory',type=Path,default=Path('notebooks'))
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    for name,nb in notebooks(a.commit).items():
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                ast.parse(''.join(cell['source']))
        path=a.directory/name
        raw=(json.dumps(nb,indent=1,ensure_ascii=False)+'\n').encode()
        if a.check:
            if path.read_bytes()!=raw:
                raise ValueError('Notebook differs: '+name)
        else:
            path.write_bytes(raw)
        print(name,'verified' if a.check else 'generated')


if __name__=='__main__':
    main()
