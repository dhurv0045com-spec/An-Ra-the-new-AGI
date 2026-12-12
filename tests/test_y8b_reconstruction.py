"""Tiny execution probes only. No development or sealed result is measured here."""
import json
import os
from pathlib import Path
import zipfile
import pytest
import torch
from experiments.avendi_y8b import campaign as c, foundation, scaling, confirmation, learning
from experiments.avendi_y8.scale import _episode_batch
from experiments.avendi_y8b.objectives import categorical_loss


def test_actual_restart_and_corruption(tmp_path):
    rows={'probe':dict(id='probe',worker='cognition',seed=7,task='acquire',updates=1,families=2)}
    ident=c.identity(rows)
    root=tmp_path/'root'
    out=tmp_path/'out'
    c.worker(rows['probe'],root,out,'cpu',ident)
    done={'probe':c.validate_done(root/'jobs/probe',rows['probe'],ident)}
    c.export(root,out,ident,rows,done,{}, {},'fixture')
    c.restore(out,tmp_path/'restart',ident,rows)
    assert c.validate_done(tmp_path/'restart/jobs/probe',rows['probe'],ident)==done['probe']
    with zipfile.ZipFile(out/'AVENDI_Y8B_RUN_FULL.zip') as z:
        z.extractall(tmp_path/'expanded')
    c.restore(tmp_path/'expanded',tmp_path/'second',ident,rows)
    with pytest.raises(ValueError):
        c.restore(tmp_path/'expanded',tmp_path/'foreign',dict(ident,protocol='changed'),rows)
    (tmp_path/'expanded/jobs/probe/policy.pt').write_bytes(b'bad')
    with pytest.raises(ValueError,match='digest'):
        c.restore(tmp_path/'expanded',tmp_path/'bad',ident,rows)


def test_sparse_dependencies_and_failed_lane():
    rows=c.registry()
    ready,blocked=c.eligible(rows,{}, {},{})
    assert any(rows[k]['stage']=='I1_ladder' for k in ready if 'stage' in rows[k])
    assert 'C-memory-7' in blocked and 'C-acquire-7' in ready
    assert 'Y8B-D-replay_35-7' in ready
    assert 'S-decision-midpoint-7' in blocked
    assert c.eligible(rows,{}, {ready[0]:'crash'}, {})[0][0]==ready[1]


def test_log_cosine_and_rank():
    batch=_episode_batch(7,2,'train')
    m=scaling._model(24,7,'cosine_log')
    loss=categorical_loss(m,batch,'logspace_loss')
    loss.backward()
    assert torch.isfinite(loss) and m.q_proj.weight.grad.norm()>0
    with torch.no_grad():
        m=scaling._model(24,7,'direct_matrix')
        m.relation_scores.copy_(torch.eye(64)*10)
    diag=scaling.addressing_diagnostics(m,batch)
    assert diag['cases'] and diag['correct_edge_top1']==1


def test_all_learning_canaries(tmp_path):
    for row in learning.jobs():
        result=learning.run(dict(row,canary=True),tmp_path/row['id'],'cpu')
        assert result['status']=='COMPLETE'


def test_scaling_paths(tmp_path):
    rows=c.registry()
    seen=set()
    for r in rows.values():
        if r['worker']!='scaling' or c.needs(r):
            continue
        path=r['stage'],r['treatment'],r['optimizer_rule']
        if path in seen:
            continue
        seen.add(path)
        row=dict(r,updates=1,batch_size=2,dev_families=2,families=2,width=24,size='small')
        c.write(tmp_path/'profile0.json',dict(groups={'reference/96':{'seconds_per_update':.001}}))
        c.worker(row,tmp_path,tmp_path,'cpu',c.identity({row['id']:row}))
        payload=torch.load(tmp_path/'jobs'/row['id']/(row['id']+'.pt'),weights_only=True)
        assert 'optimizer' not in payload and payload['resume_kind']=='inference_only'


def test_numerical_failure(tmp_path,monkeypatch):
    from experiments.avendi_y8 import scale
    row=scaling.jobs()[0]
    monkeypatch.setattr(scale,'_answer_loss',lambda m,b: next(m.parameters()).sum()*float('nan'))
    with pytest.raises(FloatingPointError):
        scaling.run(dict(row,width=16,updates=1,dev_families=1,families=2),tmp_path,'cpu')


@pytest.mark.skipif('Y8B_TEST_STAGE' not in os.environ,reason='optional real donors')
def test_donor_paths(tmp_path):
    stage=Path(os.environ['Y8B_TEST_STAGE'])
    rows=c.registry()
    seen=set()
    for r in rows.values():
        if r['seed']!=7 or not c.needs(r):
            continue
        path=(r['worker'],r.get('arm'),r.get('rule'),r.get('treatment'))
        if path in seen or r.get('arm')=='parity':
            continue
        seen.add(path)
        if r.get('parent'):
            c.worker(dict(rows[r['parent']],canary=True),tmp_path,stage,'cpu',c.identity(rows))
        row=dict(r,canary=True,updates=1,updates_per_episode=1,families=2,dev_families=2,batch_size=2,target_width=112)
        c.worker(row,tmp_path,stage,'cpu',c.identity(rows))
        assert (tmp_path/'jobs'/row['id']/'DONE.json').exists()



@pytest.mark.parametrize('route',['joint','factorized','shuffled','curriculum'])
def test_factorized(tmp_path,route):
    from experiments.avendi_y8b import surface
    result=surface.run(dict(route=route,width=16,seed=7,updates=2,families=1),tmp_path,'cpu')
    assert result['families']==6
    assert surface.run(dict(route=route,width=16,seed=7,updates=2,families=1),tmp_path,'cpu')==result


def test_production_scheduler_partial_and_resume(tmp_path,monkeypatch):
    # Real admission/wave engine with the child process replaced by a tiny worker.
    import time
    rows={k:dict(id=k,worker='cognition',task='acquire',seed=i+7,updates=1,families=1)
          for i,k in enumerate(('first','bad','third'))}
    root=tmp_path/'session'
    out=tmp_path/'out'
    for i in range(2):
        c.write(root/f'profile{i}.json',dict(groups={'reference/96':dict(seconds_per_update=.001)}))
    original=c.CampaignOrchestrator
    launched=[]
    def runner(job,env,cmd):
        k=job.worker_id
        launched.append(k)
        if k=='bad':
            return 1
        c.worker(rows[k],root,root/'donors','cpu',c.identity(rows))
        return 0
    monkeypatch.setattr(c,'CampaignOrchestrator',lambda **kw:original(**kw,in_process_runner=runner))
    monkeypatch.setattr(c,'registry',lambda:rows)
    monkeypatch.setattr(torch.cuda,'device_count',lambda:2)
    monkeypatch.setenv('Y8B_DEADLINE',str(time.time()+7200))
    c.dispatch(root,tmp_path/'missing',out,120)
    s=c.read(root/'SESSION.json')
    assert s['pending']==['bad'] and s['local_completed']==['first','third']
    assert s['status']=='PARTIAL' and not (root/'confirm.lock.json').exists()
    c.restore(out,tmp_path/'restored',s['identity'],rows)
    assert sorted(launched)==sorted(rows)


def test_lock_and_cold_score_development_fixture(tmp_path,monkeypatch):
    # Use dev-only synthetic cases. No real confirmation examples generated.
    base=dict(scaling.jobs()[0],width=16,updates=1,dev_families=2,families=2,batch_size=2)
    rows={base['id']:base}
    base['worker']='scaling'
    ident=c.identity(rows)
    c.worker(base,tmp_path,tmp_path,'cpu',ident)
    receipts={base['id']:c.validate_done(tmp_path/'jobs'/base['id'],base,ident)}
    monkeypatch.setattr(confirmation,'select',lambda *args:list(rows))
    panel=_episode_batch(823,128,'dev')
    monkeypatch.setattr(confirmation,'build_executor_episodes',lambda *a,**kw:panel)
    monkeypatch.setattr(confirmation,'_score',lambda model,episodes,**kw: __import__('experiments.avendi_y8.scale',fromlist=['_score'])._score(model,episodes,**dict(kw,split='dev')))
    fixture={base['id']:dict(base,width=3091)}
    confirmation.score_completed(fixture,receipts,ident,tmp_path,tmp_path,'cpu')
    assert (tmp_path/'confirmation/scores.json').is_file()


def test_history_folder_and_corruption(tmp_path):
    import hashlib
    name='FAKE.zip'
    raw=b'bytes'
    from unittest.mock import patch
    with patch.object(foundation,'PINS',{name:{'members':{'CAMPAIGN.json':[len(raw),hashlib.sha256(raw).hexdigest()]}}}):
        f=tmp_path/'in'/'nested'/'FAKE'/'CAMPAIGN.json'
        f.parent.mkdir(parents=True)
        f.write_bytes(raw)
        assert foundation.build(tmp_path/'in',tmp_path/'a',tmp_path/'out')[name]=='VERIFIED_SUBSET'
        f.write_bytes(b'wrong')
        assert foundation.build(tmp_path/'in',tmp_path/'b',tmp_path/'bad')[name].startswith('BLOCKED')


def test_program_operators_do_not_cross_panels():
    def patterns(panel):
        return {tuple(x[0] for x in r['operations']) for r in learning.program_cases(9,128,panel=panel)}
    a,b,z=map(patterns,('train','dev','test'))
    assert a.isdisjoint(b) and a.isdisjoint(z) and b.isdisjoint(z)


def test_full_registry_iteration_resolution(tmp_path):
    from experiments.avendi_y8b import iterations
    rows=c.registry()
    class Dev:
        def json(self,k,name):
            return {'dev_metrics':{'complete_family_accuracy':.75},'elapsed_seconds':1}
    for r in iterations.jobs():
        config,decision=iterations.resolve(r,rows,Dev())
        assert config['split']=='dev' and config['updates']==512 and decision
        assert all(rows[k]['worker']=='scaling' for k in iterations.required(r,rows))


def test_incompatible_checkpoint_rejected(tmp_path):
    job=dict(scaling.jobs()[0],width=16,updates=1,dev_families=1,families=2)
    scaling.run(job,tmp_path,'cpu')
    with pytest.raises(ValueError,match='provenance'):
        scaling.run(dict(job,seed=19),tmp_path,'cpu')


def test_both_plans_close_and_resume(tmp_path):
    rows=c.registry()
    mount=tmp_path/'input'
    mount.mkdir()
    fresh=c.choose_plan(rows,tmp_path,mount)
    assert len(fresh)==393 and all(c.needs(r) is None for r in fresh.values())
    for name in (c.intake.Y7_FULL,c.intake.Y8_FULL):
        (mount/'y8-full'/Path(name).stem).mkdir(parents=True)
    assert c.choose_plan(rows,tmp_path,mount)==rows and len(rows)==465
    for plan,donors in [(fresh,{}),(rows,{c.intake.Y7_FULL:'VERIFIED_SUBSET',c.intake.Y8_FULL:'VERIFIED_SUBSET'})]:
        done={}
        while True:
            ready,blocked=c.eligible(plan,done,{},donors)
            if not ready:
                break
            done.update(dict.fromkeys(ready))
        assert not blocked and len(done)==len(plan)
    c.write(tmp_path/'identity.json',c.identity(fresh))
    assert c.choose_plan(rows,tmp_path,mount)==fresh


def test_fresh_memory_and_parent_identity(tmp_path):
    from experiments.avendi_y8b import frozen
    plan=c.independent(c.registry())
    row=dict(plan['C-memory-7'],updates=2,families=1)
    c.worker(row,tmp_path,tmp_path,'cpu',c.identity(plan))
    out=tmp_path/'jobs'/row['id']
    assert c.read(out/'RESULT.json')['origin']=='fresh'
    assert len(torch.load(out/'fresh_memory.pt',weights_only=True)['train'])==2
    job=plan['S-drift-w96-zero-7']
    key=job['fresh_parent']
    folder=tmp_path/'jobs'/key
    folder.mkdir()
    checkpoint=folder/(key+'.pt')
    # Synthetic checkpoint fixture only, never a development receipt.
    model=scaling._model(96,7,'endpoint_loss')
    torch.save(dict(job_id=key,model=model.state_dict(),update=512),checkpoint)
    sha=c.sha(checkpoint)
    c.write(folder/'RESULT.json',dict(checkpoint_sha256=sha,seed=7,width=96,rows_seen=8192,status='COMPLETED'))
    loaded,_,_,_=frozen.executor_parent(dict(job,parent_sha=sha),out,'small','cpu')
    torch.testing.assert_close(loaded.emb.weight,model.emb.weight)
    with pytest.raises(ValueError,match='digest'):
        frozen.executor_parent(dict(job,parent_sha='bad'),out,'small','cpu')
