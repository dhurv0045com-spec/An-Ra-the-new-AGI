"""Restore unfinished, atomic checkpoints from a verified previous allocation."""
import json
from pathlib import Path
import shutil
import zipfile


def restore_partial(inputs,root,identity,rows,done):
    candidates = {}
    for path in inputs.rglob('AVENDI_Y8B_*_FULL.zip'):
        with zipfile.ZipFile(path) as z:
            session = json.loads(z.read('SESSION.json'))
            if session['identity']!=identity:
                raise ValueError('foreign partial shard')
            members=set(z.namelist())
            for key in set(rows)-set(done):
                base='jobs/'+key+'/'
                if base+key+'.json' in members and base+key+'.pt' in members:
                    step=int(json.loads(z.read(base+key+'.json'))['update'])
                    if step>candidates.get(key,(0,None))[0]:
                        candidates[key]=(step,path)
    for key,(step,path) in candidates.items():
        target=root/'jobs'/key
        target.mkdir(parents=True,exist_ok=True)
        state=target/(key+'.json')
        if state.exists() and (target/(key+'.pt')).is_file() and json.loads(state.read_text())['update']>=step:
            continue
        with zipfile.ZipFile(path) as z:
            for name in (key+'.pt',key+'.json'):
                with z.open('jobs/'+key+'/'+name) as src, (target/(name+'.tmp')).open('wb') as dst:
                    shutil.copyfileobj(src,dst)
                (target/(name+'.tmp')).replace(target/name)
    return {k:v[0] for k,v in candidates.items()}
