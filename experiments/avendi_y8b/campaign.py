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
import traceback
import time

import torch
from anra_v5.palantiri import (CampaignOrchestrator, SessionJob, build_pinned_kaggle_notebook,
                               export_session_archives, verify_session_archive)
from experiments.avendi_y8.campaign import digest, read, sha, write, REPO
from . import intake, foundation, iterations

MODULE = 'experiments.avendi_y8b.campaign'
PACKAGES = ('scaling','learning','cognition','surface','adaptation','iterations','reader_execution','control','drift','crossover','historical')


def source():
    return subprocess.check_output(['git','rev-parse','HEAD'],text=True,
                                   cwd=Path(__file__).resolve().parents[2]).strip()


def registry():
    rows = {}
    for name in PACKAGES:
        for row in importlib.import_module('.'+name,__package__).jobs():
            # The selector trains and reports all three controls in one matched job.
            if row.get('arm') in ('strategy_random','strategy_best_fixed'):
                continue
            key = row['id']
            if key in rows or not re.fullmatch(r'[A-Za-z0-9_.=-]+',key):
                raise ValueError(f'invalid or duplicate job ID {key!r}')
            rows[key] = dict(row,worker=name)
    return rows


def independent(rows):
    """Register fresh parents before any training. Never invent historical parity."""
    plan={}
    for key,row in rows.items():
        donor=needs(row)
        if donor==intake.Y7_FULL:
            continue
        item=dict(row)
        if donor==intake.Y8_FULL:
            item['origin']='fresh'
            if item.get('task')=='memory':
                item['updates']=512
            else:
                width=3091 if item.get('size')=='large' else 96
                item['fresh_parent']=f"scale-I1_ladder-endpoint_loss-w{width}-s{item['seed']}"
                if item.get('stage')=='I6_expansion':
                    item.pop('archive',None)
                    item['source_job_id']=item['fresh_parent']
        plan[key]=item
    return plan


def choose_plan(rows,root,mount):
    # A continuation always keeps its original protocol even if the mount changes.
    prior=root/'identity.json'
    paths=continuations(mount)
    if prior.exists() or paths:
        if prior.exists():
            ident=read(prior)
        else:
            with foundation.reader(paths[0]) as get,get('Y8B_INDEX.json') as f:
                ident=json.load(f)['identity']
        if ident['protocol']==digest(rows):
            return rows
        fresh=independent(rows)
        if ident['protocol']!=digest(fresh):
            raise ValueError('unknown continuation protocol')
        return fresh
    markers=[foundation.NAME]
    for name in (intake.Y7_FULL,intake.Y8_FULL):
        markers.extend((name,Path(name).stem,foundation.subset(name)))
    if any(next(mount.rglob(name),None) is not None for name in markers):
        return rows
    return independent(rows)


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
    # A crash between compaction and DONE must never feed inference weights to Adam.
    leaf=work/(row['id']+'.pt')
    if leaf.exists() and row['worker'] in ('scaling','iterations'):
        if torch.load(leaf,map_location='cpu',weights_only=True).get('resume_kind')=='inference_only':
            leaf.unlink()
    job = dict(row)
    if row.get('fresh_parent'):
        key=row['fresh_parent']
        parent=registry()[key]
        folder=root/'jobs'/key
        receipt=validate_done(folder,parent,ident)
        job['parent_sha']=receipt['files'][key+'.pt']
    if row['worker'] in ('iterations','reader_execution'):
        job['inputs']=str(inputs)
    donor = needs(row)
    if donor:
        job['archive'] = str(foundation.verify_subset(inputs/foundation.subset(donor)))
    if row.get('stage')=='I1_compute':
        profiles=[read(p)['groups']['reference/96']['seconds_per_update'] for p in root.glob('profile*.json')]
        if not profiles:
            raise ValueError('equal-time comparison requires owner GPU profiles')
        job['budget_seconds']=512*sum(profiles)/len(profiles)
    module = importlib.import_module('.'+row['worker'],__package__)
    tic = time.monotonic()
    result = module.run(job,work,device)
    if row.get('origin')=='fresh':
        result=dict(result,origin='fresh',fresh_parent=row.get('fresh_parent'),parent_sha=job.get('parent_sha'))
    if device.startswith('cuda'):
        torch.cuda.synchronize(device)
    if result.get('status') in ('FAILED','ERROR'):
        raise RuntimeError(result)
    if row['worker'] in ('scaling','iterations'):
        if result['status']=='BUDGET_STOPPED' and row.get('stage')!='I1_compute':
            raise RuntimeError('unexpected incomplete update schedule')
        # Finished leaf models are inference-only. Interruptions retain full optimizer state.
        cp = work/(row['id']+'.pt')
        payload = torch.load(cp,map_location='cpu',weights_only=True)
        for field in ('optimizer','torch_rng','cuda_rng'):
            payload.pop(field,None)
        payload['resume_kind']='inference_only'
        tmp = cp.with_suffix('.tmp')
        torch.save(payload,tmp)
        tmp.replace(cp)
        result['checkpoint_sha256']=sha(cp)
        result['checkpoint_kind']='inference_only'
        write(work/(row['id']+'.receipt.json'),result)
    write(work/'RESULT.json',result)
    members = {p.relative_to(work).as_posix():sha(p) for p in work.rglob('*')
               if p.is_file() and p.suffix not in ('.tmp','.writing','.log') and p.name!='DONE.json'}
    write(work/'DONE.json',dict(identity=ident,config=digest(row),files=members,seconds=time.monotonic()-tic))


def needs(row):
    if row.get('origin')=='fresh':
        return None
    if row['worker'] in ('control','adaptation','historical'):
        return intake.Y7_FULL
    if row['worker'] in ('drift','reader_execution','crossover') or row.get('stage')=='I6_expansion' or row.get('task')=='memory':
        return intake.Y8_FULL


def eligible(rows, done, failed, donors):
    ready, blocked = [], {}
    for k,r in rows.items():
        if k in done or k in failed:
            continue
        parents = iterations.required(r,rows) if r['worker']=='iterations' else []
        if r['worker'] in ('control','adaptation','historical') and r.get('arm')!='parity':
            parents += [f'history-parity-{i}' for i in (7,19,41)]
        if r.get('fresh_parent'):
            parents.append(r['fresh_parent'])
        if r.get('parent'):
            parents.append(r['parent'])
        donor = needs(r)
        if donor and donors.get(donor)!='VERIFIED_SUBSET':
            blocked[k] = donor
        elif set(parents)-done.keys():
            blocked[k] = sorted(set(parents)-done.keys())
        else:
            ready.append(k)
    # Endpoints first, then width ladder, then matched interventions.
    def priority(k):
        r=rows[k]
        stage=r.get('stage')
        if r.get('arm')=='parity' or r['worker']=='crossover': return 1
        if stage=='I1_ladder':
            return 0 if r['width'] in (96,3091) else 1
        if stage in ('I2_addressing','I5_interaction','I4_loss','I3_optimization','I5_factorial','I1_midpoint'):
            return 2
        if stage=='I1_compute':
            return 5
        return 3 if stage else 4
    return sorted(ready,key=priority),blocked


def continuations(mount):
    # One cumulative allocation. Only copy indexed, hash-verified members.
    paths=list(mount.rglob('AVENDI_Y8B_RUN_FULL.zip'))
    paths += [p.parent for p in mount.rglob('Y8B_INDEX.json') if not p.parent.name.upper().endswith(('_ANALYSIS','_EVIDENCE','_SUMMARY')) and (p.parent/'SESSION.json').exists()]
    if len(paths)>1:
        raise ValueError('attach just the latest Y8B RUN FULL')
    return paths


def restore(mount,root,ident,rows):
    paths=continuations(mount)
    if not paths:
        return
    path=paths[0]
    if path.is_file():
        verify_session_archive(path,expected_source_commit=ident['source'],require_sidecar_sha256=False,
                               required_members=('SESSION.json','Y8B_INDEX.json'))
    with foundation.reader(path) as get:
        with get('Y8B_INDEX.json') as f:
            index=json.load(f)
        if index['identity']!=ident:
            raise ValueError('foreign continuation')
        with get('SESSION.json') as f:
            session=json.load(f)
        if session['identity']!=ident or set(session['local_completed'])-rows.keys():
            raise ValueError('incompatible session')
        if index['files'].get('SESSION.json') is None:
            raise ValueError('unindexed session')
        for name,expected in index['files'].items():
            target=(root/name).resolve()
            if not target.is_relative_to(root.resolve()) or '\\' in name or ':' in name:
                raise ValueError('unsafe resume member')
            target.parent.mkdir(parents=True,exist_ok=True)
            tmp=target.with_name(target.name+'.restore')
            with get(name) as src,tmp.open('wb') as dst:
                shutil.copyfileobj(src,dst)
            if sha(tmp)!=expected:
                raise ValueError('resume digest mismatch '+name)
            if not target.exists():
                tmp.replace(target)
            else:
                tmp.unlink()
        for k in session['local_completed']:
            validate_done(root/'jobs'/k,rows[k],ident)


def export(root,output,ident,rows,done,failed,blocked,reason):
    pending=sorted(rows.keys()-done.keys())
    scored=(root/'confirmation/scores.json').is_file()
    gated=[k for k in done if read(root/'jobs'/k/'RESULT.json').get('status')=='GATED']
    mode='fresh' if any(r.get('origin')=='fresh' for r in rows.values()) else 'historical'
    summary=dict(mode=mode,gated=gated,identity=ident,registered=len(rows),local_completed=sorted(done),pending=pending,
                 failed=failed,blocked=blocked,stop=reason,confirmation='SCORED' if scored else 'SEALED_OR_INCOMPLETE',
                 status='PARTIAL' if pending or failed or not scored else 'TRAINING_AND_SCORING_COMPLETE')
    write(root/'SESSION.json',summary)
    files={p.relative_to(root).as_posix():p for p in root.rglob('*') if p.is_file()
           and p.suffix not in ('.tmp','.writing','.restore','.part') and p.name!='Y8B_INDEX.json'}
    write(root/'Y8B_INDEX.json',dict(identity=ident,files={k:sha(p) for k,p in files.items()}))
    files['Y8B_INDEX.json']=root/'Y8B_INDEX.json'
    evidence={k:p for k,p in files.items() if k!='Y8B_INDEX.json' and p.suffix in ('.json','.jsonl','.log','.txt')}
    analysis={k:p for k,p in evidence.items() if k in ('SESSION.json','intake.json','confirmation/scores.json')
              or k.endswith('/RESULT.json')}
    export_session_archives(root,output,prefix='AVENDI_Y8B_RUN',source_commit=ident['source'],
        protocol_sha256=ident['protocol'],status=summary['status'],full_files=files,evidence_files=evidence,
        summary_files={'SESSION.json':root/'SESSION.json'},analysis_files=analysis)
    verify_session_archive(output/'AVENDI_Y8B_RUN_FULL.zip',expected_source_commit=ident['source'],
                           required_members=('SESSION.json','Y8B_INDEX.json'))
    print('Y8B',summary['status'],len(done),'of',len(rows),'failed',len(failed),'blocked',len(blocked),reason,flush=True)


def dispatch(root,inputs,output,minutes):
    if torch.cuda.device_count()<2:
        raise RuntimeError('Select T4 x2')
    root.mkdir(parents=True,exist_ok=True)
    rows=choose_plan(registry(),root,inputs)
    print('V8-Y8B registered jobs:',len(rows),flush=True)
    ident=identity(rows)
    meta=root/'identity.json'
    if meta.exists() and read(meta)!=ident:
        raise ValueError('foreign working directory')
    write(meta,ident)
    restore(inputs,root,ident,rows)
    stage=root/'donors'
    donors=foundation.build(inputs,stage,output)
    write(root/'intake.json',donors)
    done={k:validate_done(root/'jobs'/k,r,ident) for k,r in rows.items() if (root/'jobs'/k/'DONE.json').exists()}
    failed,blocked={},{}
    stop='exhausted'
    deadline=float(os.environ.get('Y8B_DEADLINE',time.time()+60*minutes))-1800
    profiles=[read(root/f'profile{i}.json')['groups'] for i in range(2)]
    write(root/'plan.json',rows)
    wave=0
    try:
        # Optional frozen development baselines have no vote in the core lock.
        if donors.get('AVENDI_Y4_FULL.zip')=='VERIFIED_SUBSET':
            from . import historical
            for seed in (7,19,41):
                target=root/'optional'/f'y4-{seed}'
                if (target/'result.json').exists() or deadline-time.time()<600:
                    continue
                target.mkdir(parents=True,exist_ok=True)
                try:
                    value=historical.run(dict(seed=seed,arm='y4_byte',
                        archive=stage/foundation.subset('AVENDI_Y4_FULL.zip')),target,'cuda:0')
                    write(target/'result.json',value)
                except Exception:
                    write(target/'failure.json',dict(traceback=traceback.format_exc()))
                finally:
                    torch.cuda.empty_cache()
        while True:
            ready,blocked=eligible(rows,done,failed,donors)
            if not ready:
                break
            remaining=deadline-time.time()
            if remaining<120:
                stop='clock reserve'
                break
            usage=sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
            if usage+2**30*2>min(17*2**30,shutil.disk_usage(root).free):
                stop='disk reserve'
                break
            wave+=1
            engine=CampaignOrchestrator(campaign_id='Y8B',source_commit=ident['source'],
                work_dir=root/'runtime'/f'{time.time_ns()}-{wave}',max_minutes=minutes,reserve_minutes=0)
            tasks=[]
            estimates={}
            for k in ready[:2]:
                r=rows[k]
                group=r.get('treatment','reference')+'/'+str(r.get('target_width',r.get('width',96)))
                est=max(g.get(group,g['reference/96'])['seconds_per_update'] for g in profiles)
                updates=int(r.get('updates',1))
                history=[v['seconds'] for key,v in done.items() if rows[key]['worker']==r['worker']
                         and rows[key].get('stage')==r.get('stage') and rows[key].get('width')==r.get('width')
                         and rows[key].get('arm')==r.get('arm')]
                seconds=est*(512 if r.get('stage')=='I1_compute' else r.get('updates',512))
                estimates[k]=(max(history or [seconds])*1.35+60)/updates
                tasks.append(SessionJob(k,r['worker'],r['seed'],r['seed'],updates))
            plan=engine.admit_slice(tasks,measured_seconds_per_update=1.,per_job_disk_bytes=512*2**20,
                                    parallel_workers=2,per_job_seconds_per_update=estimates,outer_remaining_minutes=remaining/60)
            tasks=[t for t in tasks if t.job_id in plan['admitted_job_ids']]
            if not tasks:
                stop='admission reserve'
                break
            def command(j,_):
                return ('timeout','--kill-after=15s',str(max(1,int(deadline-time.time()))),sys.executable,
                    '-m',MODULE,'--worker',j.job_id,'--root',str(root),'--inputs',str(stage),'--device','cuda:0')
            print('WAVE',wave,[t.job_id for t in tasks],flush=True)
            engine.run_waves(tasks,command_builder=command)
            for task in tasks:
                k=task.job_id
                try:
                    done[k]=validate_done(root/'jobs'/k,rows[k],ident)
                except Exception as exc:
                    failed[k]=repr(exc)
                    print('DEFERRED',k,exc,flush=True)

        if len(done)==len(rows) and not (root/'confirmation/scores.json').exists():
            if deadline-time.time()>600:
                from .confirmation import score_completed
                score_completed(rows,done,ident,root,stage,'cuda:0')
            else:
                stop='confirmation next allocation'
    except Exception:
        stop='dispatcher exception'
        write(root/'dispatcher_error.json',dict(traceback=traceback.format_exc()))
        raise
    finally:
        export(root,output,ident,rows,done,failed,blocked,stop)



def notebook(commit):
    cmd='python -m '+MODULE
    base='/kaggle/temp/y8b'
    nb=build_pinned_kaggle_notebook(source_commit=commit,title='AVENDI V8-Y8B | reconstruction',
        repo_url=REPO,repo_dir=base+'-source',session_minutes=660,owner_authorized=True,emit_file_links=True,
        preflight_commands=tuple(f'python -m experiments.avendi_y8b.profile --device cuda:{i} --out {base}/profile{i}.json' for i in range(2)),
        launch_command=cmd+' --root '+base+' --output /kaggle/working',
        inventory_command=cmd+' --inventory',require_dual_gpu=True,mirror_outputs_to_working=True,
        preflight_cuda_canary=True,backend_modules=('experiments.avendi_y8b.plugin',),preflight_canary_backend='avendi_y8b')
    nb['cells'][0]['source'].append("\nUse Internet and two T4 GPUs. Attach the existing Y8 FULL folders for 465 jobs. No input selects 393 jobs with fresh procedural training. Do not add a second copy. Continue with just the latest AVENDI_Y8B_RUN_FULL.zip. Check SESSION.json for failed and pending work.\n")
    first=next(c for c in nb['cells'] if c['cell_type']=='code')
    first['source']=['import os, time\n', 'os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"\n',
        'os.environ["Y8B_DEADLINE"]=str(time.time()+660*60)\n',
        'os.environ["PYTHONUNBUFFERED"]="1"\n', 'os.makedirs("/kaggle/temp",exist_ok=True)\n']+first['source']
    for c in nb['cells']:
        if c['cell_type']=='code':
            c['source']=[line.replace("['git', 'clone', '--no-checkout'", "['git', 'clone', '--filter=blob:none', '--no-checkout'") for line in c['source']]
    return nb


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
        rows=choose_plan(rows,a.root,a.inputs)
        if not a.device.startswith('cuda'):
            raise ValueError('production workers require Kaggle CUDA')
        try:
            torch.cuda.set_device(a.device)
            worker(rows[a.worker],a.root.resolve(),a.inputs.resolve(),a.device,identity(rows))
        except BaseException:
            write(a.root/'failures'/(a.worker+'.json'),dict(row=rows[a.worker],traceback=traceback.format_exc()))
            raise
    else:
        dispatch(a.root.resolve(),a.inputs.resolve(),a.output.resolve(),a.minutes)


if __name__=='__main__':
    main()
