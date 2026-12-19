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
PLAN = json.loads((HERE.parent/'development_plan.json').read_bytes())
JOBS = PLAN['jobs']
BACKENDS = dict(acquire=acquire,E01=operators,E02=operators,E03=operators,
                E04=memory,E05=memory,E06=decision,X6=None)
assert len({j['job_id'] for j in JOBS})==len(JOBS)==192
assert len(PLAN['spec']['contrasts'])==54 and PLAN['scope']['passed'] and not PLAN['confirm_nominees']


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


def audit_data(seed):
    result={}
    for split in ['train','eval']:
        a,b,y = acquire.worlds(seed*100000+(50002 if split=='eval' else 1),16,2,split=='eval')
        rows=[]
        for x,view in [(a,'base'),(b,'irrelevant_edit')]:
            expected=acquire.oracle(x)
            for i in range(len(y)):
                rows.append(dict(prompt=str(x[i].tolist()),gold=int(y[i]),oracle_expected=int(expected[i]),
                                 parent_id=f'{split}-{i}',view=view,case_id=f'{split}-{i}-{view}'))
        result[split]=rows
    return result


def numeric_integrity(spec,ctx):
    """Pinned I02/I03 use ANSWER:23 as numeric gold. Preserve tests with numeric labels."""
    from dataclasses import replace
    from gauntlet.v4 import testers as t
    cases=[replace(c,gold=c.gold.split(":")[-1],value_kind="numeric")
           for c in t.build_compositional_tasks()[:8]]
    ad=ctx.adapter
    batch=ad.predict_batch(cases)
    assert len(batch)==len(cases)
    scores=[t.strict_parse_and_score(v,c,contract=ad.io_contract) for c,v in zip(cases,batch)]
    if spec.test_id=="I02":
        serial=[ad.predict_batch([c])[0] for c in cases]
        for c,v in zip(cases,serial):
            t.strict_parse_and_score(v,c,contract=ad.io_contract)
        rate=float(np.isclose(np.asarray(batch,float),np.asarray(serial,float),rtol=1e-5,atol=1e-6).mean())
        metric="numeric_serial_batch_parity"
    else:
        scores,_=t._eval_cases_scored(ctx,"numeric_head8",cases)
        rate=1-sum(r["truncated"] for r in scores)/len(cases)
        metric="numeric_non_truncation"
    if rate != 1:
        return t._fail(spec,metric,rate,n=len(cases),code="NUMERIC_INTEGRITY",subsystem="numeric_adapter",
                       detail="Numeric transport mismatch",next_action="Inspect batched evaluation",g_corr_hint="FIX_IO")
    return t._pass(spec,metric,rate,n=len(cases))


class Log:
    def __init__(self,job,device,folder):
        self.job,self.device,self.folder=job,device,folder
        self.logs=[]
        self.adapter=None

    def __call__(self,step,**metrics):
        self.logs.append(dict(step=int(step),**metrics))
        write(self.folder/'curve.json', self.logs)

    def bind(self,module,predict):
        if self.adapter is not None:
            raise ValueError('duplicate model binding')
        self.params=sum(p.numel() for p in module.parameters())
        self.module=module
        self.reached=set()
        for name,param in module.named_parameters():
            if param.requires_grad:
                param.register_hook(lambda grad,n=name:self.reached.add(n))
        self.initial=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in module.parameters())).hexdigest()
        self.adapter=Bridge.build_live_adapter(model_id=self.job['job_id'],
            architecture_id=self.job['arm_id'],io_contract='numeric_readout',module=None,
            forward_logits_fn=(lambda x: module.base(x)[0]) if isinstance(module,acquire.Executor) else None,
            device=self.device,predict_numeric_fn=predict)
        training=module.training
        module.eval()
        data=audit_data(self.job['init_seed']) if self.job['block_id']=='acquire' else None
        with torch.random.fork_rng(devices=[torch.device(self.device).index] if self.device.startswith('cuda') else []):
            report=Bridge.run_v4_stage0_preflight(self.adapter,dataset=data,fail_fast=True)
        module.train(training)
        write(self.folder/'stage0.json',report)
        if not report['preflight_passed'] or report['has_adapter_error']:
            raise RuntimeError('Stage 0 rejected '+str(self.folder))

    def finish(self):
        if self.adapter is None:
            if self.job['architecture'] not in ('price_rule','myopic'):
                raise RuntimeError('Missing live model')
            return
        if not self.reached:
            raise RuntimeError('no training gradients')
        write(self.folder/'gradient.json',dict(initial=self.initial,reached=sorted(self.reached),
            missing=sorted(set(dict(self.module.named_parameters()))-self.reached)))
        self.module.eval()
        self.adapter.module=self.module
        before=self.adapter.get_parameter_digest()
        report=Bridge.run_v4_stage1_checkpoint(self.adapter,batch_size=64,
            tester_overrides=dict(I02=numeric_integrity,I03=numeric_integrity))
        if before!=self.adapter.get_parameter_digest():
            raise RuntimeError('weight mutation')
        write(self.folder/'stage1.json',report)
        if report['has_adapter_error']:
            raise RuntimeError('Stage 1 adapter error '+str(self.folder))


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
    write(folder/'cases.json',cases)
    if not log.logs:
        write(folder/'curve.json',[])
    ckpt=folder/'weights.pt'
    torch.save({k:v.detach().cpu() for k,v in state.items()},ckpt)
    restored=torch.load(ckpt,map_location='cpu',weights_only=True)
    assert all(torch.equal(v,state[k].detach().cpu()) and torch.isfinite(v).all() for k,v in restored.items())
    write(folder/'result.json',dict(job=j,smoke=smoke,steps_requested=steps,optimizer_updates=steps if log.adapter is not None else 0,metrics=metrics,
        seconds=elapsed,parameters=getattr(log,'params',0),device=device,
        peak_bytes=torch.cuda.max_memory_allocated() if device.startswith('cuda') else 0,
        hashes={p.name:digest(p) for p in folder.iterdir() if p.name in
                ('weights.pt','gradient.json','stage0.json','stage1.json','cases.json','curve.json')}))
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
    if reports:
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
    from qualification import screen
    write(root/'development_gates.json',screen(rows,smoke))
    write(root/'contrasts.json',contrasts)
    write(root/'metrics.json',[r for r,_ in rows.values()])
    pending=[j['job_id'] for j in JOBS if (j['arm_id'],j['init_seed']) not in rows]
    status=dict(scope=192,mode='SMOKE' if smoke else 'FULL',completed=len(rows),
                pending=pending,comparisons=len(contrasts),pending_confirm_jobs=[],
                training_complete=not pending and not smoke,scientifically_complete=False,
                confirmation='CLOSED',cold_case_rescore=True)
    write(root/'STATUS.json',status)
    return status


def run_lane(root,device,lane,lanes,smoke,until):
    torch.set_num_threads(1)
    if device.startswith('cuda'):
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32=False
    for j in JOBS[lane::lanes]:
        if time.time()>=until or (root/'STOP.json').exists():
            break
        try:
            if not valid(j,root,smoke):
                job_run(j,root,device,smoke)
        except BaseException:
            write(root/f'error-{lane}.json',dict(job=j,error=traceback.format_exc()))
            write(root/'STOP.json',dict(job=j,error=traceback.format_exc()))
            raise


def export(root,out,source,smoke):
    status=read(root/'STATUS.json')
    files={p.relative_to(root).as_posix():p for p in root.rglob('*') if p.is_file() and p.suffix!='.tmp'}
    summary={n:p for n,p in files.items() if n in ('STATUS.json','metrics.json','development_gates.json','contrasts.json','identity.json','STOP.json')}
    files['development_plan.json']=HERE.parent/'development_plan.json'
    bundle=export_session_archives(root,out,prefix='MAGNETO_SMOKE' if smoke else 'MAGNETO_192',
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
    parser.add_argument('--minutes',type=float,default=630)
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
    identity=dict(source=source,platform=PLAN['platform_commit'],protocol=PLAN['protocol_sha256'],
                  smoke=args.smoke,torch=str(torch.__version__),cuda=torch.version.cuda,
                  devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                  code={p.name:digest(p) for p in HERE.glob('*.py')})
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
            for j in JOBS:
                prefix=j['job_id']+'/'
                if prefix+'result.json' not in z.namelist():
                    continue
                for name in ('result.json','weights.pt','cases.json','stage0.json','stage1.json','curve.json','gradient.json'):
                    if prefix+name in z.namelist():
                        z.extract(prefix+name,root)
                valid(j,root,args.smoke)
    if (root/'identity.json').exists() and read(root/'identity.json')!=identity:
        raise ValueError('Incompatible existing results, use clean output directory')
    write(root/'identity.json',identity)
    if (root/'STOP.json').exists():
        raise RuntimeError('Previous error, inspect STOP.json before retrying in a fresh session')
    end=time.time()+60*args.minutes
    lanes=min(2,max(1,torch.cuda.device_count()))
    common=[sys.executable,'-B',str(Path(__file__).resolve()),'--out',str(out)]
    if args.smoke:
        common+=['--smoke']
    workers=[subprocess.Popen(common+['--lane',str(i),'--lanes',str(lanes),'--until',str(end)])
             for i in range(lanes)]
    codes=[p.wait() for p in workers]
    try:
        subprocess.run(common+['--analyze'],check=True)
    except Exception:
        write(root/'STATUS.json',dict(training_complete=False,scientifically_complete=False,
                                     error=traceback.format_exc()))
        raise
    finally:
        export(root,out,source,args.smoke)
    if any(codes):
        raise RuntimeError(f"Worker failure {codes}, inspect STOP.json")
    status=read(root/'STATUS.json')
    if args.smoke and (status['pending'] or status['comparisons']!=54):
        raise RuntimeError('Incomplete wiring sweep')
    print(status['completed'],'of 192 jobs,',status['comparisons'],'of 54 comparisons',flush=True)


if __name__=='__main__':
    main()
