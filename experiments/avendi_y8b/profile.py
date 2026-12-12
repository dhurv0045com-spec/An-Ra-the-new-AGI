"""Measure synchronized forward/backward/update and scoring time on both owner devices."""
import argparse
from pathlib import Path
import time
import torch
from experiments.avendi_y8.campaign import read, write
from experiments.avendi_y8.scale import _answer_loss, _episode_batch, _score
from . import scaling


def timings(model,batch,device):
    opt=torch.optim.AdamW(model.parameters(),lr=1e-3)
    def sync():
        if device.startswith('cuda'):
            torch.cuda.synchronize(device)
    def update():
        opt.zero_grad()
        loss=_answer_loss(model,batch)
        if not torch.isfinite(loss):
            raise FloatingPointError('calibration loss')
        loss.backward()
        opt.step()
    update()
    sync()
    tic=time.perf_counter()
    for _ in range(3):
        update()
    sync()
    duration=(time.perf_counter()-tic)/3
    tic=time.perf_counter()
    _score(model,batch,mode='engineering',arm='profile',seed=7,split='dev')
    sync()
    return duration,(time.perf_counter()-tic)/len(batch)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--device',required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    if not args.device.startswith('cuda'):
        raise ValueError('owner hardware profiling requires CUDA')
    from anra_v5.elendril.training import configure_device
    from tempfile import TemporaryDirectory
    from . import learning
    device=configure_device(args.device)
    torch.cuda.set_device(device)
    torch.zeros(1,device=device).add_(1)
    torch.cuda.synchronize(device)
    with TemporaryDirectory() as work:
        for row in learning.jobs():
            if row['version']==2 and row['seed']==7:
                learning.run(dict(row,canary=True),Path(work)/row['id'],device)
    # Production uses FP32 with deterministic data seeds. Probe the same kernels.
    torch.use_deterministic_algorithms(False)
    batch=_episode_batch(74311,2,'train')
    from .architectures import ARMS
    groups=[('reference',w,'small') for w in scaling.WIDTHS]
    widths={'multihead':3087,'hybrid':1189,'transformer':512,'continuous':1563}
    for arch,width in widths.items():
        groups.append((arch,width,'large'))
    groups.extend((t,widths[arch],'large') for t,arch in ARMS.items())
    result={}
    for arm,width,size in groups:
        torch.cuda.reset_peak_memory_stats(args.device)
        m=scaling._model(width,7,arm,size).to(args.device)
        duration,score=timings(m,batch,args.device)
        result[arm+'/'+str(width)]={'seconds_per_update':duration,'seconds_per_score_case':score,
                                   'peak_bytes':torch.cuda.max_memory_allocated(args.device),
                                   'parameters':sum(p.numel() for p in m.parameters())}
        del m
        torch.cuda.empty_cache()
    write(args.out,dict(device=torch.cuda.get_device_name(args.device),groups=result))


if __name__=='__main__':
    main()
