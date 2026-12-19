"""Independent CPU pilot check. Rehydrate Mcore from final weights and replay both inputs."""
from hashlib import sha256
from pathlib import Path
import argparse,json,statistics
import torch
import kernel

ARMS=['joint','additive','fixed','no_whitening']
SEEDS=[7,19,41]
read=lambda p:json.loads(p.read_bytes())


def run(root):
    torch.set_num_threads(1)
    rows=[]
    plan=read(Path(__file__).with_name('plan.json'))
    for seed in SEEDS:
        worlds=None
        for arm in ARMS:
            folder=root/f'Mcore-Mcore_{arm}-{seed}'
            r=read(folder/'result.json')
            assert r['job'] in plan['jobs'] and r['device']=='cpu' and r['optimizer_updates']==1024 and not r['smoke']
            for name,digest in r['hashes'].items():
                assert sha256((folder/name).read_bytes()).hexdigest()==digest
            assert read(folder/'stage0.json')['preflight_passed'] and not read(folder/'stage1.json')['has_adapter_error']
            m=kernel.Kernel('compact',False)
            m.load_state_dict(torch.load(folder/'weights.pt',map_location='cpu',weights_only=True))
            m.eval()
            cases=read(folder/'cases.json')
            labels=[(c['id'],c['target'],c['edited_target']) for c in cases]
            if worlds is None:
                worlds=labels
            assert worlds==labels and len(labels)==1536
            for i in range(0,len(cases),64):
                batch=cases[i:i+64]
                c=batch[0]
                d,L,k=c['domain'],c['length'],c['condition']
                x=kernel.sample(60000000+seed*10000+d*100+L,64,L,d,k,c['noise'])
                with torch.no_grad():
                    pred,bind,_,_,_,buy,_=m(x,arm)
                    assert pred.argmax(1).tolist()==[z['prediction'] for z in batch]
                    assert bind.argmax(1).tolist()==[z['observed_binding'] for z in batch]
                    assert buy.tolist()==[z['paid'] for z in batch]
                    x['decoded'][:,2]=x['decoded'][:,0]
                    x['raw'][:,2]=x['raw'][:,0]
                    assert m(x,arm)[0].argmax(1).tolist()==[z['edited'] for z in batch]
                for z in batch:
                    for initial,goal in [('start','target'),('original','edited_target')]:
                        state=z[initial]
                        for op in z['program']:
                            state=([1,0,2,3],[0,2,3,1],[0,1,0,1])[(op-d)%3][state]
                        assert state==z[goal]
                    assert z['score']==int(z['prediction']==z['target'])
            mtr=dict(r['metrics'])
            for field in ['condition','length','domain','reversible']:
                for value in sorted({z[field] for z in cases}):
                    mtr[f'{field}_{value}']=statistics.mean(z['score'] for z in cases if z[field]==value)
            changed=[z for z in cases if z['target']!=z['edited_target']]
            mtr['changed_target_count']=len(changed)
            mtr['changed_joint']=statistics.mean(int(z['score'] and z['edited']==z['edited_target']) for z in changed)
            rows.append(dict(seed=seed,arm=arm,cases=len(cases),seconds=r['seconds'],metrics=mtr,
                hashes=r['hashes'],stage0=read(folder/'stage0.json')['counts'],stage1=read(folder/'stage1.json')['counts']))
    means={}
    for arm in ARMS:
        sr=[r['metrics'] for r in rows if r['arm']==arm]
        means[arm]={k:statistics.mean(r[k] for r in sr) for k,v in sr[0].items() if isinstance(v,(float,int))}
    return dict(device='cpu',torch=str(torch.__version__),mode='isolated development pilot',fits=len(rows),
        seeds=SEEDS,updates_per_fit=1024,cold_replayed_rows=sum(r['cases'] for r in rows),means=means,rows=rows,
        kernel_sha256=sha256(Path(kernel.__file__).read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
        limitations=['Direct job_run calls outside the notebook supervisor. No session archive or campaign-level Stage 2.',
                     'Pilot subset chosen for mechanism inspection. No sealed inference or GPU timing.',
                     'Clean and noisy views share base worlds. Use seeds for replication.'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    result=run(args.root)
    Path(__file__).with_name('pilot.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('Cold replay',result['cold_replayed_rows'])
    for k,v in result['means'].items():
        print(k,{a:round(v[a],4) for a in ('primary','joint_edit','changed_joint','utility','condition_10','length_64','wrong_key','scrambled','no_purchase')})
