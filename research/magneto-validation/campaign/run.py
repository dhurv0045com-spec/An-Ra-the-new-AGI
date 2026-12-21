"""Magneto development campaign. Job-atomic recovery, with no confirmation access."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
import numpy as np
import torch
from anra_v5.planthir.gauntlet_bridge import GauntletBridge as Bridge
from anra_v5.palantiri import export_session_archives, verify_session_archive
import memory_screen as memory
import operators, decision, acquire

HERE = Path(__file__).resolve().parent
GREEN=os.environ.get('HEX_GREEN')=='1'
PLAN_FILE=HERE.parents[1]/'green/plan.json' if GREEN else HERE.parent/'development_plan.json'
PLAN=json.loads(PLAN_FILE.read_bytes())
JOBS = PLAN['jobs']
BACKENDS = dict(acquire=acquire,E01=operators,E02=operators,E03=operators,
                E04=memory,E05=memory,E06=decision,X6=None)
if GREEN:
    import latent, evidence
    BACKENDS['G7']=latent
    import transfer, stack, kernel, lifting, growth, allocation, policy, thinking, y8memory, graft7
    BACKENDS.update(Mtransfer=transfer,Mstack=stack,Mcore=kernel,Mscale=kernel,Mwide=kernel,Mlift=lifting,Mgrow=growth,
                    Malloc=allocation,Mpolicy=policy,Mthink=thinking,My8=y8memory,Mx7=graft7)
assert len({j['job_id'] for j in JOBS})==len(JOBS)==(432 if GREEN else 192)
assert len(PLAN['spec']['contrasts'])==(121 if GREEN else 54) and PLAN['scope']['passed'] and not PLAN['confirm_nominees']


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,sort_keys=True,default=scalar),encoding='utf8')
    tmp.replace(p)


def scalar(x):
    if isinstance(x,(np.generic,torch.Tensor)):
        return x.item()
    raise TypeError(type(x))


from live import Log as LiveLog
from recovery import Recovery
from session import ordered_waves, supervise
from analysis8 import enrich
import handoff
import shutil


class Log(Recovery, LiveLog):
    pass


def identify(block, seed, case):
    # Generator coordinates, shared across matched arms. Hash the public prompt
    # where one is available so repeated presentations remain in one cluster.
    if block.startswith('M'):
        key=[block,seed,case.get('world',case.get('prompt',case['id']))]
    elif block=='G7':
        key=[block,case['tokens'],case['edited']]
    elif block.startswith('E06'):
        key=['decision',case['id']]
    elif block=='acquire':
        key=[block,case['prompt']]
    elif block=='E01':
        key=[block,seed,case['start'],case['program']]
    elif block=='X6':
        key=[block,case['ast_hashes']]
    elif block=='E02':
        n,_,world,_=case['id'].split(':')
        key=[block,seed,n,world]
    else:
        key=[block,seed,case['id']]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


def job_run(j,root,device,smoke):
    folder=root/j['job_id']
    folder.mkdir(exist_ok=True,parents=True)
    seed=j['init_seed']
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    log=Log(j,device,folder)
    block=j['block_id']
    backend=BACKENDS[block.split('-')[0]]
    if block=='X6':
        import historical_graft as backend
    os.environ['ANRA_OPERATOR_TINY']='1' if smoke else '0'
    steps=4 if smoke else j['updates']
    args=(j['architecture'],seed,steps,device,'tiny' if smoke and block in ('acquire','X6') else j['scale'],log)
    start=time.perf_counter()
    if device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    metrics,cases,state=backend.run(*args) if backend==decision else backend.run(block,*args)
    if device.startswith('cuda'):
        torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    assert cases and len({str(c['id']) for c in cases})==len(cases)
    assert np.isfinite([float(c['score']) for c in cases]+[float(metrics['primary'])]).all()
    log.finish()
    if log.adapter is not None and not log.logs:
        raise RuntimeError('missing training telemetry')
    for case in cases:
        case['world_id']=identify(block,seed,case)
    write(folder/'cases.json',cases)
    write(folder/'curve.json',log.logs)
    if not log.logs:
        write(folder/'curve.json',[])
    ckpt=folder/'weights.pt'
    torch.save({k:v.detach().cpu() for k,v in state.items()},ckpt)
    restored=torch.load(ckpt,map_location='cpu',weights_only=True)
    assert all(torch.equal(v,state[k].detach().cpu()) and torch.isfinite(v).all() for k,v in restored.items())
    handoff.create(folder,j,device,read(root/'identity.json')['source'],smoke)
    write(folder/'result.json',dict(wall_seconds=time.perf_counter()-start,restored_cursor=log.cursor,job=j,smoke=smoke,steps_requested=steps,optimizer_updates=steps if log.adapter is not None else 0,metrics=metrics,
        seconds=elapsed,parameters=getattr(log,'params',0),device=device,
        peak_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0,
        hashes={p.name:digest(p) for p in folder.iterdir() if p.name in
                ('weights.pt','GAUNTLET_X6_HANDOFF.zip','diagnostics.json','gradient.json','stage0.json','stage1.json','cases.json','curve.json')}))
    if log.directory.exists():
        shutil.rmtree(log.directory)
    print(j['job_id'],round(float(metrics['primary']),4),round(elapsed,2),'s',flush=True)


def read(p):
    return json.loads(p.read_bytes())


def valid(j,root,smoke):
    d=root/j['job_id']
    if not (d/'result.json').exists():
        return False
    rec=read(d/'result.json')
    if not {'cases.json','weights.pt','curve.json'} <= set(rec['hashes']):
        raise ValueError('Incomplete job receipt')
    if rec['job']!=j or rec['smoke']!=smoke:
        raise ValueError(f"Invalid job identity {d}")
    for name,h in rec['hashes'].items():
        if Path(name).name!=name:
            raise ValueError(name)
        if digest(d/name)!=h:
            raise ValueError(f"Corrupt {d/name}")
    return True


def scores(block,cases):
    if block.startswith('E06'):
        cases=[c for c in cases if c['id'].startswith('sensor-')]
    elif block=='E01':
        cases=[c for c in cases if c['endpoint']!='iid']
    elif block=='E02':
        cases=[c for c in cases if c['endpoint']!='singular']
    verified={}
    for c in cases:
        if block.startswith('E06'):
            value=(c['low']['utility']+c['high']['utility'])/2
        elif block.startswith('E03'):
            value=float(np.mean(np.equal(c['prediction'],c['target'])))
        elif block=='X6':
            value=float(all(c['valid_utf8']) and c['prediction']==c['target'])
        elif block=='acquire':
            value=float(all(v==c['target'] for v in c['predictions']))
        else:
            value=float(c['prediction']==c['target'])
        if not np.isclose(value,float(c['score']),atol=1e-6):
            raise ValueError(f"Case replay mismatch {block} {c['id']}")
        verified[str(c['id'])]=value
    if len(verified)!=len(cases):
        raise ValueError('Duplicate evidence')
    return verified


def analyze(root,smoke):
    rows={}
    reports=[]
    for j in JOBS:
        if not valid(j,root,smoke):
            continue
        d=root/j['job_id']
        r=read(d/'result.json')
        obs=scores(j['block_id'],read(d/'cases.json'))
        if not np.isclose(np.mean(list(obs.values())),r['metrics']['primary'],atol=1e-6):
            raise ValueError(f"Cold case replay failed {d}")
        rows[j['arm_id'],j['init_seed']]=(r,obs)
        if (d/'stage1.json').exists():
            reports.append(read(d/'stage1.json'))
    if GREEN:
        evidence.magneto(root,rows,PLAN,smoke)
        evidence.score(root,rows,PLAN,reports)
    elif reports:
        stage2=Bridge.run_v4_stage2_campaign(reports,out_dir=root/'gauntlet')
        write(root/'stage2.json',stage2)
        if stage2['has_adapter_error']:
            raise RuntimeError('Stage 2 adapter error')
    contrasts=[]
    rng=np.random.default_rng(741)
    for spec in PLAN['spec']['contrasts']:
        pairs=[]
        deltas=[]
        for seed in (7,19,41):
            left=rows.get((spec['treatment_arm'],seed))
            right=rows.get((spec['control_arm'],seed))
            if not left or not right:
                continue
            a,b=left[1],right[1]
            if a.keys()!=b.keys():
                raise ValueError(f"Unpaired {spec}")
            delta=np.array([a[k]-b[k] for k in sorted(a)])
            deltas.append(delta)
            pairs.append(dict(seed=seed,n=len(delta),difference=float(delta.mean())))
        if len(pairs)==3:
            # Cluster at seed level. All renderings and repeated states stay together.
            vals=np.array([p['difference'] for p in pairs])
            ci=np.quantile(rng.choice(vals,(10000,3)).mean(1),[.025,.975]).tolist()
            item=dict(**spec,pairs=pairs,mean=float(vals.mean()),seed_interval=ci)
            if spec['block_id'].startswith('E06'):
                # Same 96 distinct worlds across fits. Resample paired worlds only once.
                worlds=np.stack(deltas).mean(0)
                item['world_interval']=np.quantile(rng.choice(worlds,(10000,len(worlds))).mean(1),
                                                   [.025,.975]).tolist()
            contrasts.append(item)
    sys.path.insert(0,str(HERE))
    from qualification import screen
    write(root/'development_gates.json',screen(rows,smoke))
    write(root/'contrasts.json',contrasts)
    write(root/'metrics.json',[r for r,_ in rows.values()])
    enrich(root,PLAN,rows,smoke)
    pending=[j['job_id'] for j in JOBS if (j['arm_id'],j['init_seed']) not in rows]
    status=dict(scope=len(JOBS),mode='SMOKE' if smoke else 'FULL',completed=len(rows),
                pending=pending,comparisons=len(contrasts),pending_confirm_jobs=[],
                training_complete=not pending and not smoke,scientifically_complete=False,
                confirmation='CLOSED',cold_case_rescore=True)
    if GREEN:
        evidence.finish(root,status,smoke)
    write(root/'STATUS.json',status)
    return status


def run_lane(root,device,lane,lanes,smoke,until):
    torch.set_num_threads(1)
    if device.startswith('cuda'):
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32=False
    assigned=read(root/'dispatch.json')['lanes'][lane]
    by_id={j['job_id']:j for j in JOBS}
    for jid in assigned:
        j=by_id[jid]
        if time.time()>=until or (root/'STOP.json').exists():
            break
        if GREEN and not smoke and shutil.disk_usage(root).free < 3*1024**3:
            print('Stopping before next fit to reserve disk for recovery and export',flush=True)
            break
        try:
            if not valid(j,root,smoke):
                job_run(j,root,device,smoke)
        except BaseException:
            write(root/f'error-{lane}.json',dict(job=j,error=traceback.format_exc()))
            if GREEN:
                write(root/'CRASH_RECEIPT.json',dict(job=j,error=traceback.format_exc()))
            write(root/f'STOP-{lane}.json',dict(job=j,error=traceback.format_exc()))
            (root/'STOP.json').write_bytes((root/f'STOP-{lane}.json').read_bytes())
            raise


def export(root,out,source,smoke):
    status=read(root/'STATUS.json')
    files={p.relative_to(root).as_posix():p for p in root.rglob('*') if p.is_file() and p.suffix!='.tmp' and not any(t.startswith('.pending-') for t in p.parts)}
    summary={n:p for n,p in files.items() if n in ('STATUS.json','dispatch.json','obligation_ledger.json','decision_diagnostics.json','metrics.json','development_gates.json','contrasts.json','identity.json','STOP.json')}
    files['development_plan.json']=PLAN_FILE
    if GREEN:
        summary.update({n:p for n,p in files.items() if '/' not in n and p.suffix in ('.md','.json','.jsonl')})
    prefix=('GREEN' if GREEN else 'MAGNETO_192') if not smoke else ('GREEN_SMOKE' if GREEN else 'MAGNETO_SMOKE')
    if GREEN:
        from delivery import deliver
        return deliver(root,out,prefix,files,summary,source,PLAN['protocol_sha256'],status,smoke)
    bundle=export_session_archives(root,out,prefix=prefix,
        source_commit=source,protocol_sha256=PLAN['protocol_sha256'],full_files=files,
        summary_files=summary,include_v6_manifest=True,stored_binaries=True,status='PARTIAL' if not status['training_complete'] else 'COMPLETE')
    for path in bundle['archives'].values():
        verification=verify_session_archive(path,expected_source_commit=source)
        if not verification['verified']:
            raise ValueError(path)
        print('Verified',path,flush=True)


def main():
    import subprocess
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--minutes',type=float,default=660)
    parser.add_argument('--lane',type=int)
    parser.add_argument('--lanes',type=int,default=1)
    parser.add_argument('--until',type=float,default=0)
    parser.add_argument('--analyze',action='store_true')
    args=parser.parse_args()
    if args.minutes<=0:
        parser.error("minutes must be positive")
    out=args.out.resolve()
    root=out/('smoke_jobs' if args.smoke else 'jobs')
    root.mkdir(parents=True,exist_ok=True)
    if args.lane is not None:
        device=f'cuda:{args.lane}' if torch.cuda.is_available() else 'cpu'
        run_lane(root,device,args.lane,args.lanes,args.smoke,args.until)
        return
    if args.analyze:
        print(analyze(root,args.smoke)['completed'],'jobs rescored')
        return
    if not args.smoke and not torch.cuda.is_available():
        raise RuntimeError('Select a Kaggle GPU accelerator for FULL')
    source=os.environ.get('MAGNETO_SOURCE') or subprocess.check_output(
        ['git','rev-parse','HEAD'],cwd=HERE,text=True).strip()
    identity=dict(revisions=json.loads(os.environ.get('MAGNETO_REVISIONS','{}')),source=source,platform=PLAN['platform_commit'],protocol=PLAN['protocol_sha256'],
                  smoke=args.smoke,torch=str(torch.__version__),cuda=torch.version.cuda,
                  devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                  code={p.name:digest(p) for p in [*HERE.glob('*.py'),*(PLAN_FILE.parent.glob('*.py') if GREEN else [])]})
    if args.resume:
        if (root/'identity.json').exists():
            raise RuntimeError('Resume into a clean output directory')
        import zipfile
        archive=args.resume
        receipt=verify_session_archive(archive,expected_source_commit=source,require_sidecar_sha256=False)
        if not receipt['verified']:
            raise ValueError('Resume archive verification failed')
        with zipfile.ZipFile(archive) as z:
            if json.loads(z.read('identity.json'))!=identity:
                raise ValueError('Only resume this same notebook, environment and mode')
            if GREEN:
                for seed in {j['init_seed'] for j in JOBS if j['block_id']=='Mx7'}:
                    name=graft7.warm_path(root,seed).name
                    if name in z.namelist():
                        z.extract(name,root)
            for j in JOBS:
                prefix=j['job_id']+'/'
                if prefix+'result.json' not in z.namelist():
                    for path in z.namelist():
                        if path.startswith(prefix+'restart/') and not path.endswith('/'):
                            z.extract(path,root)
                    continue
                for name in ('result.json','weights.pt','cases.json','stage0.json','stage1.json','curve.json','gradient.json','diagnostics.json','GAUNTLET_X6_HANDOFF.zip'):
                    if prefix+name in z.namelist():
                        z.extract(prefix+name,root)
                if GREEN and not (root/prefix/'weights.pt').exists():
                    # Compact exports keep final model files beside the archive.
                    external=archive.parent/'jobs'/prefix/'weights.pt'
                    if not external.is_file():
                        raise ValueError(f'Attach the matching jobs directory beside GREEN_FULL.zip. Missing {external}')
                    shutil.copyfile(external,root/prefix/'weights.pt')
                valid(j,root,args.smoke)
    if (root/'identity.json').exists() and read(root/'identity.json')!=identity:
        raise ValueError('Incompatible existing results, use clean output directory')
    write(root/'identity.json',identity)
    if (root/'STOP.json').exists():
        raise RuntimeError('Previous error, inspect STOP.json before retrying in a fresh session')
    if GREEN:
        evidence.attach(root,out,args.smoke,identity)
    start=float(os.environ.get('MAGNETO_STARTED',time.time()))
    deadline=start+args.minutes*60
    hard=deadline-min(1500,args.minutes*60*.15)
    end=hard-min(600,args.minutes*60*.10)
    lanes=min(2,max(1,torch.cuda.device_count()))
    pending=[j for j in JOBS if not valid(j,root,args.smoke)]
    if GREEN:
        waves=[]
        for priority in (True,False):
            subset=[j for j in pending if j['block_id'].startswith('M')==priority]
            waves.extend(ordered_waves(subset,PLAN['spec']['contrasts'],lanes))
    else:
        waves=ordered_waves(pending,PLAN['spec']['contrasts'],lanes)
    queues=[[w[i]['job_id'] for w in waves if i<len(w)] for i in range(lanes)]
    actual=[jid for q in queues for jid in q]
    assert len(actual)==len(set(actual)) and set(actual)=={j['job_id'] for j in pending}
    write(root/'dispatch.json',dict(lanes=queues,session_start=start,stop_at=end,watchdog=hard,
                                    target=deadline,scope=len(JOBS),pending=len(actual)))
    print('Dispatch',len(actual),'pending of',len(JOBS),'on',lanes,'worker(s)',flush=True)
    common=[sys.executable,'-B',str(Path(__file__).resolve()),'--out',str(out)]
    if args.smoke:
        common+=['--smoke']
    workers=[subprocess.Popen(common+['--lane',str(i),'--lanes',str(lanes),'--until',str(end)])
             for i in range(lanes)]
    codes=supervise(workers,end,hard,root,total=len(JOBS))
    try:
        subprocess.run(common+['--analyze'],check=True)
    except Exception:
        write(root/'STATUS.json',dict(training_complete=False,scientifically_complete=False,
                                     error=traceback.format_exc()))
        raise
    finally:
        export(root,out,source,args.smoke)
    if any(codes) and ((root/'STOP.json').is_file() or time.time()<hard):
        raise RuntimeError(f"Worker failure {codes}, inspect STOP.json")
    status=read(root/'STATUS.json')
    if status['pending'] or status['comparisons']!=len(PLAN['spec']['contrasts']):
        if GREEN and not args.smoke and not (root/'STOP.json').exists():
            print('PARTIAL. Continue using GREEN_FULL.zip',flush=True)
            return
        raise RuntimeError(f"PARTIAL: {len(status['pending'])} pending. Verified archive exported. Resume in a fresh session.")
    print(status['completed'],'of',len(JOBS),'jobs,',status['comparisons'],'of',len(PLAN['spec']['contrasts']),'comparisons',flush=True)


if __name__=='__main__':
    main()
