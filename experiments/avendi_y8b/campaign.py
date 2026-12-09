"""Development dispatch with measured wave admission, immutable receipts and portable shards."""
import argparse
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

import torch
from anra_v5.palantiri import (CampaignOrchestrator, SessionJob, build_pinned_kaggle_notebook,
                               export_session_archives, verify_session_archive)
from experiments.avendi_y8.campaign import digest, read, sha, write, REPO
from . import intake

MODULE = 'experiments.avendi_y8b.campaign'
PACKAGES = ('scaling','learning','cognition','surface','adaptation','iterations','reader_execution','control','drift')


def source():
    return subprocess.check_output(['git','rev-parse','HEAD'],text=True,
                                   cwd=Path(__file__).resolve().parents[2]).strip()


def registry():
    rows = {}
    for name in PACKAGES:
        for row in importlib.import_module('.'+name,__package__).jobs():
            key = row['id']
            if key in rows or not re.fullmatch(r'[A-Za-z0-9_.=-]+',key):
                raise ValueError(f'invalid or duplicate job ID {key!r}')
            rows[key] = dict(row,worker=name)
    return rows


def identity(rows):
    return {'source':source(),'protocol':digest(rows)}


def validate_done(folder, row, ident):
    receipt = read(folder/'DONE.json')
    if receipt['identity']!=ident or receipt['config']!=digest(row) or not receipt['files']:
        raise ValueError(f'receipt identity mismatch {folder.name}')
    for member,expected in receipt['files'].items():
        path = (folder/member).resolve()
        if not path.is_relative_to(folder.resolve()) or sha(path)!=expected:
            raise ValueError(f'artifact hash mismatch {folder.name}/{member}')
    return receipt


def worker(row,root,inputs,device,ident):
    work = root/'jobs'/row['id']
    work.mkdir(parents=True,exist_ok=True)
    if (work/'DONE.json').exists():
        return validate_done(work,row,ident)
    job = dict(row)
    if row['worker'] in ('iterations','reader_execution'):
        job['inputs']=str(inputs)
    if row['worker'] in ('scaling','reader_execution','drift') or row.get('task')=='memory':
        archive = intake.find_input(inputs,intake.Y8_FULL)
        if archive is None:
            raise FileNotFoundError(intake.Y8_FULL)
        job['archive'] = str(archive)
    if row['worker'] in ('adaptation','control'):
        donor = intake.find_input(inputs,intake.Y7_FULL)
        if donor is None:
            raise FileNotFoundError(intake.Y7_FULL)
        job['archive'] = str(donor)
    if row.get('stage')=='I1_compute':
        profiles=[read(p)['groups']['reference/96']['seconds_per_update'] for p in root.glob('profile*.json')]
        if not profiles:
            raise ValueError('equal-time comparison requires owner GPU profiles')
        job['budget_seconds']=512*sum(profiles)/len(profiles)
    module = importlib.import_module('.'+row['worker'],__package__)
    tic = time.monotonic()
    result = module.run(job,work,device)
    if device.startswith('cuda'):
        torch.cuda.synchronize(device)
    write(work/'RESULT.json',result)
    members = {p.relative_to(work).as_posix():sha(p) for p in work.rglob('*')
               if p.is_file() and p.suffix not in ('.tmp','.writing','.log') and p.name!='DONE.json'}
    write(work/'DONE.json',dict(identity=ident,config=digest(row),files=members,seconds=time.monotonic()-tic))


def resume(inputs,rows,ident):
    done = {}
    for path in sorted(inputs.rglob('AVENDI_Y8B_*_FULL.zip')):
        verify_session_archive(path,expected_source_commit=ident['source'],require_sidecar_sha256=False,
                               required_members=('SESSION.json',))
        with zipfile.ZipFile(path) as z:
            session = json.loads(z.read('SESSION.json'))
            if session['identity']!=ident:
                raise ValueError('foreign resume shard '+str(path))
            for key in session['local_completed']:
                receipt = json.loads(z.read(f'jobs/{key}/DONE.json'))
                if receipt['identity']!=ident or receipt['config']!=digest(rows[key]):
                    raise ValueError('foreign completion '+key)
                for name,expected in receipt['files'].items():
                    import hashlib
                    with z.open(f'jobs/{key}/{name}') as f:
                        if hashlib.file_digest(f,'sha256').hexdigest()!=expected:
                            raise ValueError('corrupt resumed member '+name)
                if key in done and done[key]!=receipt:
                    raise ValueError('conflicting resume record '+key)
                done[key] = receipt
    return done


def dispatch(root,inputs,output,minutes):
    if torch.cuda.device_count()<2:
        raise RuntimeError('FULL requires two CUDA devices')
    root.mkdir(parents=True,exist_ok=True)
    rows = registry()
    ident = identity(rows)
    meta=root/'identity.json'
    if meta.exists() and read(meta)!=ident:
        raise ValueError('work directory belongs to another protocol or source')
    write(meta,ident)
    old = resume(inputs,rows,ident)
    from .recovery import restore_partial
    restore_partial(inputs,root,ident,rows,old)
    historical = intake.audit(inputs)
    write(root/'intake.json',historical)
    existing = {k:validate_done(root/'jobs'/k,row,ident) for k,row in rows.items()
                if (root/'jobs'/k/'DONE.json').exists()}
    deadline = time.monotonic()+60*(minutes-30)
    local = dict(existing)
    stop = None
    confirmed = False
    try:
        while time.monotonic()<deadline:
            pending = [r for k,r in rows.items() if k not in old and k not in local]
            if not pending:
                break
            usage = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
            if 3*usage+2*2**30 > min(19.5*2**30,usage+shutil.disk_usage(root).free):
                stop = 'export_reserve'
                break
            scale_workers={'scaling','iterations','surface','drift'}
            def stage_number(r):
                return int(r['stage'][1]) if str(r.get('stage','')).startswith('I') else 9
            earliest=min((stage_number(r) for r in pending if r['worker'] in scale_workers),default=9)
            def measured(r):
                times = [v['seconds'] for k,v in (old|local).items()
                         if rows[k]['worker']==r['worker'] and rows[k].get('width')==r.get('width')
                         and rows[k].get('treatment',rows[k].get('arm'))==r.get('treatment',r.get('arm'))]
                if r.get('stage')=='I1_compute':
                    baseline=[read(p)['groups']['reference/96']['seconds_per_update'] for p in root.glob('profile*.json')]
                    return max(times or [512*max(baseline,default=1.)*3+180])*1.5
                predictions=[]
                for profile in root.glob('profile*.json'):
                    groups=read(profile)['groups']
                    width=r.get('target_width',r.get('width',0))
                    estimate=groups.get(str(r.get('treatment'))+'/'+str(width)) or groups.get('reference/'+str(width))
                    if estimate:
                        predictions.append(estimate['seconds_per_update']*int(r.get('updates',512))+
                                           estimate['seconds_per_score_case']*128*8*3)
                return max(times or predictions or [600.])*1.5
            from .iterations import required
            admitted = [r for r in pending if measured(r)<deadline-time.monotonic() and
                        (r['worker'] not in scale_workers or stage_number(r)==earliest) and
                        (r['worker']!='iterations' or set(required(r,rows)) <= (old.keys()|local.keys())) and
                        (not r.get('parent') or r['parent'] in (old.keys()|local.keys())) and
                        (r['worker'] not in ('adaptation','control') or historical['archives'][intake.Y7_FULL])]
            if not admitted:
                stop = "missing_Y7_donor" if all(r["worker"] in ("adaptation","control") for r in pending) and not historical["archives"][intake.Y7_FULL] else "clock_or_dependency_reserve"
                break
            spent = sum(v['seconds'] for k,v in (old|local).items() if rows[k]['worker'] in scale_workers)
            total = sum(v['seconds'] for v in (old|local).values())
            preferred = 'scaling' if spent<=.55*total else 'other'
            admitted.sort(key=lambda r: (r['worker'] in scale_workers)!=(preferred=='scaling'))
            wave = admitted[:2]
            engine = CampaignOrchestrator(campaign_id='Y8B',source_commit=ident['source'],work_dir=root/'runtime')
            tasks = [SessionJob(r['id'],r['worker'],r['seed'],r['seed'],int(r.get('updates',1))) for r in wave]
            def command(j,_):
                return ('timeout','--kill-after=15s',str(max(1,int(deadline-time.monotonic()))),sys.executable,'-m',MODULE,'--worker',j.job_id,'--root',str(root),'--inputs',str(inputs),'--device','cuda:0')
            outcome = engine.run_waves(tasks,command_builder=command)
            for r in wave:
                folder = root/'jobs'/r['id']
                if (folder/'DONE.json').exists():
                    local[r['id']] = validate_done(folder,r,ident)
            if outcome['status']!='COMPLETE' and time.monotonic()>=deadline:
                stop='clock_checkpoint'
                break
            if outcome['status']!='COMPLETE':
                raise RuntimeError('worker failure; see runtime wave logs')
        if set(rows)==set(old)|set(local):
            from .confirmation import score_completed
            score_completed(rows,old|local,ident,root,inputs,'cuda:0')
            confirmed = True
    finally:
        pending = sorted(set(rows)-old.keys()-local.keys())
        summary = dict(identity=ident,registered=len(rows),local_completed=sorted(local),
                       resumed=sorted(old),pending=pending,stop=stop,status='PARTIAL' if pending else 'DEV_FINISHED',
                       confirmation='SCORED' if confirmed else 'SEALED_OR_INCOMPLETE')
        write(root/'SESSION.json',summary)
        files = {p.relative_to(root).as_posix():p for p in root.rglob('*') if p.is_file() and
                 p.suffix not in ('.tmp','.writing')}
        evidence = {k:p for k,p in files.items() if p.suffix in ('.json','.jsonl','.log')}
        tag = digest({'jobs':sorted(local),'segments':{k:p.stat().st_size for k,p in files.items() if p.suffix=='.pt'}})[:12]
        export_session_archives(root,output,prefix='AVENDI_Y8B_'+tag,source_commit=ident['source'],
            protocol_sha256=ident['protocol'],status=summary['status'],full_files=files,evidence_files=evidence,
            summary_files={'SESSION.json':root/'SESSION.json'},analysis_files={'SESSION.json':root/'SESSION.json',
                                                                               'intake.json':root/'intake.json'})


def notebook(commit):
    cmd = 'python -m '+MODULE
    return build_pinned_kaggle_notebook(source_commit=commit,title='Avendi V8-Y8B development campaign',
        repo_url=REPO,repo_dir='/kaggle/working/y8b-source',session_minutes=660,owner_authorized=True,emit_file_links=True,
        preflight_commands=('python -m experiments.avendi_y8b.miniature',)+tuple(f'python -m experiments.avendi_y8b.profile --device cuda:{i} --out /kaggle/working/y8b/profile{i}.json' for i in range(2)),
        launch_command=cmd+' --root /kaggle/working/y8b --output /kaggle/working',
        inventory_command=cmd+' --inventory',require_dual_gpu=True,mirror_outputs_to_working=True,
        discover_kaggle_inputs=(intake.Y8_FULL,intake.Y7_FULL),preflight_cuda_canary=True,
        backend_modules=('experiments.avendi_y8b.plugin',),preflight_canary_backend='avendi_y8b')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--inventory', action='store_true')
    p.add_argument('--worker')
    p.add_argument('--root',type=Path,default=Path('runs/y8b'))
    p.add_argument('--output',type=Path,default=Path('.'))
    p.add_argument('--inputs',type=Path,default=Path('/kaggle/input'))
    p.add_argument('--minutes',type=int,default=int(os.getenv('PLANTHIR_SESSION_MINUTES',660)))
    p.add_argument('--device',default='cpu')
    a = p.parse_args()
    rows = registry()
    if a.inventory:
        print(json.dumps(rows,indent=2))
    elif a.worker:
        if not a.device.startswith('cuda'):
            raise ValueError('production workers require Kaggle CUDA')
        worker(rows[a.worker],a.root.resolve(),a.inputs.resolve(),a.device,identity(rows))
    else:
        dispatch(a.root.resolve(),a.inputs.resolve(),a.output.resolve(),a.minutes)


if __name__=='__main__':
    main()
