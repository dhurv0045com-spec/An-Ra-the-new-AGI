"""Exercise the real dispatch, custody, raw rescore and cross-allocation resume on a tiny CPU job."""
from pathlib import Path
from tempfile import TemporaryDirectory
from . import campaign
from .confirmation import independent
from .surface import family
import numpy as np


def rehearse():
    job=dict(id='C-test-acquire-7',worker='cognition',seed=7,task='acquire',updates=1,families=2)
    rows={job['id']:job}
    ident=campaign.identity(rows)
    with TemporaryDirectory() as td:
        root=Path(td)/'root'
        inputs=Path(td)/'input'
        inputs.mkdir()
        campaign.worker(job,root,inputs,'cpu',ident)
        receipt=campaign.validate_done(root/'jobs'/job['id'],job,ident)
        campaign.export(root,inputs,ident,rows,{job['id']:receipt},{},{},'engineering')
        target=Path(td)/'restart'
        campaign.restore(inputs,target,ident,rows)
        assert campaign.validate_done(target/'jobs'/job['id'],job,ident)==receipt
        worlds=family(np.random.default_rng(731),8,1,2)
        raw=[dict(case_id=str(i),family_id='fixture',live_rows=[(int(a),int(b)) for a,_,b in e],
                  depth=2,query=int(q),gold=int(y),prediction=int(y)) for i,(e,q,_,y) in enumerate(worlds)]
        assert independent(raw,1)=={'fixture':True}
        raw[0]['prediction']=-1
        assert independent(raw,1)=={'fixture':False}
        return {'archive_resume_verified':True,'raw_family_rescore_verified':True,'updates':1}


if __name__=='__main__':
    print(rehearse())
