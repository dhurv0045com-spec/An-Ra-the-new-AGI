"""Exercise the real dispatch, custody, raw rescore and cross-allocation resume on a tiny CPU job."""
from pathlib import Path
from tempfile import TemporaryDirectory
from anra_v5.palantiri import export_session_archives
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
        campaign.write(root/'SESSION.json',dict(identity=ident,local_completed=[job['id']]))
        files={p.relative_to(root).as_posix():p for p in root.rglob('*') if p.is_file()}
        export_session_archives(root,inputs,prefix='AVENDI_Y8B_test',status='PARTIAL',source_commit=ident['source'],
            protocol_sha256=ident['protocol'],full_files=files,summary_files={'SESSION.json':root/'SESSION.json'},
            analysis_files={'SESSION.json':root/'SESSION.json'},evidence_files={'SESSION.json':root/'SESSION.json'})
        replay=campaign.resume(inputs,rows,ident)
        assert replay=={job['id']:receipt}
        worlds=family(np.random.default_rng(731),8,1,2)
        raw=[dict(case_id=str(i),family_id='fixture',live_rows=[(int(a),int(b)) for a,_,b in e],
                  depth=2,query=int(q),gold=int(y),prediction=int(y)) for i,(e,q,_,y) in enumerate(worlds)]
        assert independent(raw,1)=={'fixture':True}
        raw[0]['prediction']=-1
        assert independent(raw,1)=={'fixture':False}
        return {'archive_resume_verified':True,'raw_family_rescore_verified':True,'updates':1}


if __name__=='__main__':
    print(rehearse())
