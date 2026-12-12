"""Recover compatible development probes, without reopening historical holdouts."""
from experiments.avendi_y8 import composition, diagnostics, donors, memory, retention, history
from experiments.avendi_y8.campaign import write


def jobs():
    arms=('parity','compose','twins','edge_memory','reset','memory')+retention.ARMS
    return [dict(id=f'history-{a}-{s}',seed=s,arm=a) for s in (7,19,41) for a in arms]


def run(job,output,device):
    archive,seed,arm=job['archive'],job['seed'],job['arm']
    tiny=bool(job.get('canary'))
    if arm=='parity':
        value=donors.foundation(seed,archive,device)
        if not value['parity_passed']:
            write(output/'mismatch.json',value)
            raise ValueError('Y7 archived development parity failed')
        return value
    if arm=='compose':
        value=composition.run(archive,seed,device,tiny)
    elif arm=='memory':
        value=memory.run(seed,archive,device,tiny,output/'memory.pt')
    elif arm in retention.ARMS:
        value=retention.run(donors.load_voi(archive,seed,device),arm,seed,device,tiny,output/'retention.pt')
    elif arm=='y4_byte':
        value=history.run(arm,seed,archive,device,tiny)
    else:
        value=diagnostics.run(arm,archive,seed,device,tiny)
    write(output/'observations.json',value)
    return dict(arm=arm,seed=seed,status=value.get('status','COMPLETE'),
                scope='new development probe, historical confirmation remains sealed')
