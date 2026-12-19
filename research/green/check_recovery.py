"""Inject real optimizer interruptions. Run with the prepared GREEN import tree."""
import os, sys, tempfile
from pathlib import Path
import torch
from prepare import BASE
sys.path.insert(0,str(BASE))
import run


class Cut(Exception):
    pass


def check(job):
    with tempfile.TemporaryDirectory() as d:
        base=Path(d)
        left,right=base/'continuous',base/'recovered'
        for root in (left,right):
            run.write(root/'identity.json',dict(source='a'*40))
        run.job_run(job,left,'cpu',True)
        original=run.Log.checkpoint
        def stop(self,step,*args,**kw):
            original(self,step,*args,**kw)
            if step==2:
                raise Cut()
        run.Log.checkpoint=stop
        try:
            run.job_run(job,right,'cpu',True)
        except Cut:
            pass
        else:
            raise AssertionError('interruption not reached')
        finally:
            run.Log.checkpoint=original
        run.job_run(job,right,'cpu',True)
        a,b=left/job['job_id'],right/job['job_id']
        assert run.read(b/'result.json')['restored_cursor']==2
        assert run.read(a/'cases.json')==run.read(b/'cases.json')
        wa,wb=[torch.load(p/'weights.pt',map_location='cpu',weights_only=True) for p in (a,b)]
        assert wa.keys()==wb.keys() and all(torch.equal(wa[k],wb[k]) for k in wa)
        print('PARITY',job['job_id'],flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    os.environ['MAGNETO_INTERVAL']='2'
    assert run.GREEN
    representatives={x['treatment_arm'] for x in run.PLAN['spec']['contrasts'] if x['block_id'].startswith('M')}
    for j in run.JOBS:
        if j['init_seed']==7 and (j['arm_id'] in representatives or j['block_id']=='G7' or j['architecture'] in ('post_project_replay_expand','no_replay','graft')):
            check(j)
