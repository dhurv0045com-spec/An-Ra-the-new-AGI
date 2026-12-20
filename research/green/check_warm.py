"""Race intentionally different X7 warm starts and check their next AdamW update."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import torch
import graft7


def test():
    torch.set_num_threads(1)
    torch.manual_seed(41)
    with TemporaryDirectory() as d:
        path=graft7.warm_path(Path(d),41)
        barrier=Barrier(4)
        def compete(pair):
            i,m=pair
            opt=torch.optim.AdamW(m.parameters(),lr=.0003)
            p=next(m.parent.parameters())
            p.grad=torch.full_like(p,i+1.)
            opt.step()
            with torch.no_grad():
                p.add_(i)
            barrier.wait(timeout=60)
            sha=graft7.share_parent(path,m,opt,41,1,'tiny')
            p.grad=torch.ones_like(p)
            opt.step()
            return sha,bytes(m.warm_digest.tolist()),p.detach().clone(),opt.state[p]['exp_avg'].clone()
        models=[graft7.Graft(arm,'tiny',41) for arm in graft7.ARMS]
        with ThreadPoolExecutor(4) as pool:
            results=list(pool.map(compete,enumerate(models)))
        assert len({r[:2] for r in results})==1
        assert all(torch.equal(r[k],results[0][k]) for k in (2,3) for r in results)
        try:
            graft7.share_parent(path,models[0],torch.optim.AdamW(models[0].parameters()),7,1,'tiny')
        except ValueError as e:
            assert 'Incompatible X7' in str(e)
        else:
            raise AssertionError('wrong seed accepted')
        print('PASS concurrent publication, parameter and AdamW parity, foreign seed rejection')


if __name__=='__main__':
    test()
