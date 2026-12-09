import json
from pathlib import Path
import zipfile
import pytest
import torch

from experiments.avendi_y8b import campaign, confirmation, recovery, release, surface
from experiments.avendi_y8b.architectures import ARMS, build
from experiments.avendi_y8.scale import _episode_batch, _answer_loss


def test_pinned_release_contains_independent_resume_guard():
    import ast
    docs=release.notebooks('a'*40)
    for nb in docs.values():
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                ast.parse(''.join(cell['source']))
    historic=docs['AVENDI_Y8_HISTORICAL_CONTINUATION.ipynb']
    assert 'Attach exactly one' in ''.join(historic['cells'][1]['source'])


def test_partial_cohort_never_selects():
    with pytest.raises(ValueError,match='complete'):
        confirmation.select({'missing':{}},{},None)


def test_restore_partial_latest(tmp_path):
    inputs=tmp_path/'in'
    inputs.mkdir()
    ident={'source':'abc','protocol':'xyz'}
    for step in (8,16):
        with zipfile.ZipFile(inputs/f'AVENDI_Y8B_{step}_FULL.zip','w') as z:
            z.writestr('SESSION.json',json.dumps({'identity':ident}))
            z.writestr('jobs/test/test.json',json.dumps({'update':step}))
            z.writestr('jobs/test/test.pt',str(step))
    root=tmp_path/'restore'
    assert recovery.restore_partial(inputs,root,ident,{'test':{}},{})=={'test':16}
    assert (root/'jobs/test/test.pt').read_bytes()==b'16'
    with pytest.raises(ValueError,match='foreign'):
        recovery.restore_partial(inputs,root,{}, {'test':{}},{})


@pytest.mark.parametrize('arm',list(ARMS))
def test_repaired_models_backward(arm):
    torch.set_num_threads(1)
    model=build(arm,24,7,'small')
    batch=_episode_batch(74,1,'train')[:2]
    loss=_answer_loss(model,batch)
    loss.backward()
    grads=[p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().max()>0 for g in grads)


def test_surface_lifecycle(tmp_path):
    torch.set_num_threads(1)
    row=dict(width=12,seed=7,updates=1,families=1)
    result=surface.run(row,tmp_path,'cpu')
    assert result['families']==6
    repeat=surface.run(row,tmp_path,'cpu')
    assert result==repeat


def test_two_lanes_fail_independently_and_resume(tmp_path):
    from anra_v5.palantiri import CampaignOrchestrator, SessionJob
    rows=[SessionJob('alpha','reader',7,7,1),SessionJob('beta','reader',19,19,1)]
    seen={}
    def runner(job,env,cmd):
        seen.setdefault(job.worker_id,[]).append(env['PLANTHIR_ASSIGNED_DEVICE'])
        return int(job.worker_id=='beta' and len(seen['beta'])==1)
    engine=CampaignOrchestrator(campaign_id='smoke',source_commit='a'*40,work_dir=tmp_path,in_process_runner=runner)
    def cmd(job,root):
        return ('python','-V')
    first=engine.run_waves(rows,command_builder=cmd)
    assert first['status']=='PARTIAL'
    assert seen=={'alpha':['cuda:0'],'beta':['cuda:1']}
    second=engine.run_waves(rows,command_builder=cmd,resume=True)
    assert second['status']=='COMPLETE' and len(seen['alpha'])==1 and len(seen['beta'])==2
