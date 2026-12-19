"""Build an offline Palantiri notebook from two clean, pinned source trees."""
import argparse
from pathlib import Path
import base64
import hashlib
import json
import lzma
import subprocess
import sys
from x6_source import sources

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PLAN=json.loads((HERE.parent/'development_plan.json').read_bytes())
RUN='research/magneto-validation/campaign/'
OUTPUT=ROOT/'notebooks'/'MAGNETO_192_KAGGLE.ipynb'


def bundle(platform):
    roots=['gauntlet','anra_v5','v5_model','v5_contracts','v5_evaluation','v5_objectives','v5_training','v5_data']
    paths=[p for d in roots for p in (platform/d).rglob('*.py')]
    paths.extend([platform/'tools/elendril_v6_export.py',platform/'v5_checkpointing.py',platform/'LICENSE'])
    files={p.relative_to(platform).as_posix():p.read_bytes() for p in paths}
    files.update(sources())
    files['tools/__init__.py']=b''
    extras=['anra/core/hexcore_state.py','training/hexcore_muon.py',
            'research/hexcore-grand-validation/models.py','research/hexcore-grand-validation/historical_worker.py',
            'research/hexcore-grand-validation/results/kaggle-review/b_x2_episode_rescore.csv',
            'research/gen_c_v10_nextgen/hexblock_v8.py','research/gen_c_v10_nextgen/hexcore_muon_v4.py',
            'research/magneto-validation/development_plan.json']
    for path in extras+[RUN+p.name for p in HERE.glob('*.py') if p.name not in ('build.py','x6_source.py')]:
        files[path]=(ROOT/path).read_bytes()
    for d in ['anra','anra/core','training']:
        files[d+'/__init__.py']=b''
    data=bytearray()
    for name,b in sorted(files.items()):
        data.extend(f'{len(b)} {name}\n'.encode()+b)
    return lzma.compress(bytes(data),preset=7)


def build(platform,source):
    from anra_v5.planthir.notebooks import (build_pinned_kaggle_notebook,serialize_pinned_notebook,
                                           verify_pinned_notebook_bytes)
    payload=bundle(platform)
    sha=hashlib.sha256(payload).hexdigest()
    nb=build_pinned_kaggle_notebook(source_commit=source,title='Magneto | 192 public development jobs',
        launch_command=['python','-B',RUN+'run.py','--out','/kaggle/working','--minutes','600'],
        owner_authorized=True,session_minutes=600,emit_file_links=True,
        preflight_commands=[['python','-m',mod,cmd] for mod,cmd in [
            ('anra_v5.palantiri','shield'),('anra_v5.palantiri','scientific-shield'),
            ('gauntlet','selfcheck'),('gauntlet','calibrate-v4')]]+
            [['python','-B',RUN+'preflight.py']])
    boot=f"""# Offline source snapshot. No credentials, network, or external dataset.
import os, sys, base64, hashlib, io, lzma, tempfile
from pathlib import Path
raw=base64.b85decode({base64.b85encode(payload).decode()!r})
assert hashlib.sha256(raw).hexdigest()=={sha!r}
home=Path(tempfile.mkdtemp(prefix='magneto_'))
stream=io.BytesIO(lzma.decompress(raw))
while header:=stream.readline():
    size,name=header.decode().rstrip().split(' ',1)
    path=(home/name).resolve()
    assert home in path.parents
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(stream.read(int(size)))
os.chdir(home)
os.environ['PYTHONPATH']=str(home)
os.environ['MAGNETO_SOURCE']={source!r}
os.environ['PYTHONDONTWRITEBYTECODE']='1'
print('Verified source',os.environ['MAGNETO_SOURCE'],home)
"""
    nb['cells'][0]['source']=['# Magneto × Hexcore · 192 development jobs\n',
        'Select a Kaggle GPU (two T4s preferred) and Run All. Internet can stay off. ',
        'A four-update wiring sweep precedes full training. Download MAGNETO_192_FULL.zip and its SHA-256. ',
        'To continue a partial run, attach the previous FULL zip as input and set RESUME below. ',
        'Smoke outcomes are engineering checks. No private evaluation or promotion.']
    cfg="""# Owner controls
MODE = 'FULL'  # or 'SMOKE'
RESUME = None  # e.g. '/kaggle/input/previous/MAGNETO_192_FULL.zip'
MINUTES = 600
"""
    nb['cells'].insert(1,dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=cfg.splitlines(True)))
    nb['cells'].insert(2,dict(cell_type='code',metadata={},execution_count=None,outputs=[],source=boot.splitlines(True)))
    for i,cell in enumerate(nb['cells']):
        cell['id']=f'magneto-{i}'
        if cell['cell_type']!='code':
            continue
        code=''.join(cell['source'])
        # Replace the standard network checkout with the digest-verified offline closure.
        code=code.replace("subprocess.check_call(['git', 'checkout', SOURCE_SHA])",
                          "assert os.environ['MAGNETO_SOURCE'] == SOURCE_SHA")
        if 'LAUNCH_CMD = ' in code:
            code+="""
assert MODE in ('SMOKE','FULL') and 0 < MINUTES <= 640
assert MODE=='FULL' or RESUME is None
LAUNCH_CMD[-1]=str(MINUTES)
if MODE=='SMOKE':
    LAUNCH_CMD.append('--smoke')
if RESUME:
    LAUNCH_CMD.extend(['--resume',RESUME])
"""
        if 'PREFLIGHT_COMMANDS = ' in code:
            code=code.replace('for pf_cmd in PREFLIGHT_COMMANDS:',"""if MODE=='FULL':
    if not torch.cuda.is_available():
        raise RuntimeError('Enable a Kaggle GPU accelerator or choose SMOKE')
    PREFLIGHT_COMMANDS.append(['python','-B','research/magneto-validation/campaign/run.py','--smoke','--out','/kaggle/working'])
for pf_cmd in PREFLIGHT_COMMANDS:""")
        compile(code,'notebook','exec')
        cell['source']=code.splitlines(True)
    nb['metadata']['magneto_payload_sha256']=sha
    OUTPUT.write_bytes(serialize_pinned_notebook(nb))
    check=verify_pinned_notebook_bytes(OUTPUT,nb)
    assert check['match'] and check['parsed_match']
    print(json.dumps(check))
    if check['byte_size']>=1000000:
        raise ValueError('notebook exceeds 1 MB')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('platform',type=Path)
    parser.add_argument('--source',default='HEAD')
    args=parser.parse_args()
    platform=args.platform.resolve()
    def revision(cwd,ref):
        return subprocess.check_output(['git','rev-parse',ref],cwd=cwd,text=True).strip()
    assert revision(platform,'HEAD')==PLAN['platform_commit']
    sys.path.insert(0,str(platform))
    build(platform,revision(ROOT,args.source))
