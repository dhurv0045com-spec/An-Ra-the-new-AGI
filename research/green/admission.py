"""No optimizer updates before the full-size X6 handshake on each worker device."""
import json, os, sys, traceback
from pathlib import Path
import torch
from prepare import BASE, PINS
sys.path.insert(0,str(BASE))
import run
import preflight
from evidence import save,read
import gauntlet

class Passed(Exception):
    pass

class Inspect(run.Log):
    def bind(self,*a,**kw):
        super().bind(*a,**kw)
        raise Passed()

def main(out):
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    assert Path(gauntlet.__file__).resolve().parent.parent==Path(os.environ['GREEN_ENV']).resolve()
    print('Using pinned Gauntlet',gauntlet.__file__,flush=True)
    original=run.Log
    run.Log=Inspect
    receipts={}
    try:
        for lane in range(min(2,max(1,torch.cuda.device_count()))):
            device=f'cuda:{lane}' if torch.cuda.is_available() else 'cpu'
            if device!='cpu':
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32=False
            for block,arm in [('Mcore','joint'),('Mscale','joint'),('Mwide','joint'),('Mx7','cdce'),('X6','graft'),('G7','autonomous')]:
                job=next(j for j in run.JOBS if j['block_id']==block and j['architecture']==arm and j['init_seed']==7)
                folder=out/'admission'/str(lane)
                try:
                    run.job_run(job,folder,device,False)
                except Passed:
                    receipts[f'{lane}-{block}']=read(folder/job['job_id']/'stage0.json')
                    print('FULL SHAPE STAGE 0 PASS',device,job['job_id'],flush=True)
                else:
                    raise RuntimeError('missing full-shape gate')
    finally:
        run.Log=original
        save(out/'GREEN_ADMISSION.json',receipts)
    preflight.checks()
    import gates,neon,magnet,replay,stream
    control=[dict(id=str(i),prediction=i,target=0,score=1-i) for i in range(2)]
    values=list(run.scores('G7',control).values())
    assert values==[1,0]
    data=dict(source=os.environ['MAGNETO_SOURCE'],pins=PINS,scorer_controls=values,
              fixtures=gates.run(7,True,'cpu'),paired={},replay=replay.run())
    f=data['fixtures']['results']
    assert f['hx01_10']['all_passed'] and f['hx17_19']['all_passed']
    assert all(row['passed'] for row in f['hx11_13']+f['hx14_16'])
    assert all(row['pass'] for row in f['v10'].values())
    assert data['replay']['certificates']['theorems_verified']==27
    for seed in [7,19,41]:
        n=neon.run(seed,False,'cpu')
        assert all(n['tests'].values())
        data['paired'][str(seed)]=dict(neon=n,stream=stream.run(seed),magnet=magnet.run(seed,False,'cpu'))
    save(out/'GREEN_REFERENCES.json',data)
    assert read(out/'GREEN_REFERENCES.json')['scorer_controls']==[1,0]
    print('GREEN reference evidence saved',flush=True)

if __name__=='__main__':
    output=Path(sys.argv[1])
    try:
        main(output)
    except BaseException:
        save(output/'CRASH_RECEIPT.json',dict(error=traceback.format_exc()))
        raise
