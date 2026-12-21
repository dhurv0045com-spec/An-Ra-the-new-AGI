"""Build the small online Palantiri notebook from a committed GREEN campaign."""
from pathlib import Path
import io,json,subprocess,sys,zipfile
from prepare import ROOT,PINS
sys.path.insert(0,str(ROOT))
from anra_v5.planthir.notebooks import (build_pinned_kaggle_notebook,serialize_pinned_notebook,
                                        verify_pinned_notebook_bytes)

URL='https://github.com/dhurv0045com-spec/An-Ra-the-new-AGI.git'
OUT=ROOT/'notebooks/HEXCORE_MAGNETO.ipynb'
WORK='/kaggle/working'
RUN='research/magneto-validation/campaign/run.py'


def build(source):
    with zipfile.ZipFile(io.BytesIO(subprocess.check_output(['git','archive','--format=zip',source,
        'research/green','research/magneto-validation/campaign','research/gen_c_v10_nextgen'],cwd=ROOT))) as z:
        for path in z.namelist():
            if path.endswith(('.py','.json')):
                assert z.read(path).replace(b'\r\n',b'\n')==(ROOT/path).read_bytes().replace(b'\r\n',b'\n'),path
    commands=[['python','-m',mod,name] for mod,name in (
        ('anra_v5.palantiri','shield'),('anra_v5.palantiri','scientific-shield'),
        ('gauntlet','selfcheck'),('gauntlet','calibrate-v4'),('anra_v5.palantiri','gauntlet-v4-discover'))]
    nb=build_pinned_kaggle_notebook(source_commit=source,title='Hexcore Magneto I–III | Post-NB4 development',
        launch_command=['python','-B',RUN,'--out',WORK,'--minutes','660'],repo_url=URL,
        owner_authorized=True,session_minutes=660,emit_file_links=True,preflight_commands=commands)
    nb['metadata']['green_revisions']=PINS
    nb['cells'][0]['source']=['# Hexcore Magneto I–III · 11-hour session · 432 jobs / 121 comparisons\n',
        'Enable **Internet** and **GPU T4 ×2** in Kaggle. Run All. A single GPU is supported. ',
        'The first cell records the budget start. The launcher verifies a public source commit and loads the pinned Gauntlet package. ',
        'Full-size X6, G7 and Magneto handshakes precede the reduced sweep. C01–C07 are unavailable on specialist readouts. ',
        '228 new Magneto jobs have priority. Earlier 204 jobs follow. Read MAGNETO.md for coverage and results. ',
        'Download GREEN_FULL.zip, GREEN_SUMMARY.zip and both checksums. Read STORAGE.json and STATUS.json. For a split export also keep jobs/ beside GREEN_FULL.zip. ',
        'To resume, attach your intact GREEN_FULL.zip in a new session and set RESUME below.']
    config="""# Owner controls
MODE = 'FULL'  # SMOKE permits CPU and ends after engineering checks
RESUME = None
import os, time, json, tempfile, sys
from pathlib import Path
os.environ['MAGNETO_STARTED']=str(time.time())
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import torch
work=Path('/kaggle/working')
work.mkdir(exist_ok=True,parents=True)
devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
probe=dict(devices=devices,mode=MODE,torch=str(torch.__version__),cuda=torch.version.cuda,minutes=660)
print(probe,flush=True)
(work/'GREEN_LAUNCH.json').write_text(json.dumps(probe))
if MODE not in ('FULL','SMOKE') or (MODE=='SMOKE' and RESUME):
    raise ValueError('Invalid mode or resume')
if MODE=='FULL' and not devices:
    raise RuntimeError('Select a GPU accelerator before running FULL')
if RESUME and not Path(RESUME).is_file():
    raise FileNotFoundError(RESUME)
scratch=Path(tempfile.mkdtemp(prefix='hexgreen_'))
"""
    nb['cells'].insert(1,dict(cell_type='code',execution_count=None,outputs=[],metadata={},source=config.splitlines(True)))
    for i,cell in enumerate(nb['cells']):
        cell['id']=f'green-{i}'
        if cell['cell_type']!='code':
            continue
        s=''.join(cell['source'])
        if 'SOURCE_SHA = ' in s:
            s=s.replace('rp = Path(REPO_DIR)','rp = scratch / REPO_DIR')
            s=s.replace("subprocess.check_call(['git', 'clone', '--no-checkout', REPO_URL, str(rp)])",
                "subprocess.check_call(['git','init','-q',str(rp)])\n        subprocess.check_call(['git','remote','add','origin',REPO_URL],cwd=str(rp))")
            s=s.replace("subprocess.check_call(['git', 'fetch', 'origin'], cwd=str(rp))",
                "raise RuntimeError('Pinned source fetch failed. Check Kaggle Internet access.')")
            s=s.replace('run_env = dict(os.environ)',"""repo=Path.cwd()
envdir=scratch/'runtime'
subprocess.check_call([sys.executable,'-B','research/green/prepare.py',str(envdir)])
os.environ.update(HEX_GREEN='1',GREEN_ENV=str(envdir),MAGNETO_SOURCE=SOURCE_SHA,
                  MAGNETO_REVISIONS=__PINS__,PYTHONDONTWRITEBYTECODE='1',
                  PYTHONPATH=os.pathsep.join(map(str,[envdir,repo,repo/'research/green'])))
os.chdir(envdir)
LAUNCH_CMD[2]=str(repo/LAUNCH_CMD[2])
if MODE=='SMOKE':
    LAUNCH_CMD.append('--smoke')
if RESUME:
    LAUNCH_CMD.extend(['--resume',str(RESUME)])
CAMPAIGN_MODE=MODE
run_env = dict(os.environ)""".replace('__PINS__',repr(json.dumps(PINS))))
        if 'PREFLIGHT_COMMANDS = ' in s:
            s=s.replace('for pf_cmd in PREFLIGHT_COMMANDS:',"""PREFLIGHT_COMMANDS.append([sys.executable,'-B',str(repo/'research/green/admission.py'),str(work)])
if MODE=='FULL':
    PREFLIGHT_COMMANDS.append([sys.executable,'-B',LAUNCH_CMD[2],'--out',str(work),'--smoke'])
for pf_cmd in PREFLIGHT_COMMANDS:
    print('Checking',pf_cmd,flush=True)""")
            s=s.replace("Path('CRASH_RECEIPT.json')","(work/'LAUNCH_ERROR.json')")
        compile(s,cell['id'],'exec')
        cell['source']=s.splitlines(True)
    OUT.write_bytes(serialize_pinned_notebook(nb))
    receipt=verify_pinned_notebook_bytes(OUT,nb)
    assert receipt['match'] and receipt['parsed_match'] and receipt['byte_size']<30000
    print(receipt)

if __name__=='__main__':
    build(subprocess.check_output(['git','rev-parse',sys.argv[1] if len(sys.argv)>1 else 'HEAD'],cwd=ROOT,text=True).strip())
