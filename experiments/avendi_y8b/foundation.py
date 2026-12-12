"""Content-pinned donor subsets. No archive paths are ever extracted by name."""
import hashlib
import json
import shutil
import zipfile
from contextlib import contextmanager
from pathlib import Path

PINS = json.loads(Path(__file__).with_name('historical.json').read_text())
NAME = 'AVENDI_Y8B_FOUNDATION.zip'


def subset(name):
    return 'subset-' + name


@contextmanager
def reader(source):
    if source.is_dir():
        yield lambda key: (source/key).open('rb')
    else:
        with zipfile.ZipFile(source) as z:
            if len(z.namelist()) != len(set(z.namelist())):
                raise ValueError('duplicate archive paths')
            yield z.open


def verify_subset(path):
    name = path.name.removeprefix('subset-')
    expected = PINS[name]['members']
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(expected):
            raise ValueError('unexpected donor members')
        for key,(size,digest) in expected.items():
            with z.open(key) as f:
                if z.getinfo(key).file_size != size or hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                    raise ValueError('invalid donor '+key)
    return path


def _contains(pack,name):
    with zipfile.ZipFile(pack) as z:
        return name in z.namelist()


def build(mount, stage, output):
    stage.mkdir(parents=True,exist_ok=True)
    output.mkdir(parents=True,exist_ok=True)
    status = {}
    packs = list(mount.rglob(NAME))
    for name,pin in PINS.items():
        target = stage/subset(name)
        tmp = target.with_suffix('.part')
        try:
            candidates = [p for p in mount.rglob(subset(name)) if p.is_file()]
            if target.is_file():
                verify_subset(target)
            elif candidates or (packs and _contains(packs[0],target.name)):
                if len(packs)+len(candidates)!=1:
                    raise ValueError('ambiguous foundation')
                if candidates:
                    shutil.copyfile(candidates[0],tmp)
                else:
                    with reader(packs[0]) as get, get(target.name) as src, tmp.open('wb') as dst:
                        shutil.copyfileobj(src,dst)
                tmp.replace(target)
                verify_subset(target)
            else:
                sources = [p for p in mount.rglob(name) if p.is_file()]
                sources += [p for p in mount.rglob(Path(name).stem) if (p/'CAMPAIGN.json').is_file()]
                if not sources:
                    status[name]='MISSING'
                    continue
                if len(sources)!=1:
                    raise ValueError('ambiguous '+name)
                with reader(sources[0]) as get, zipfile.ZipFile(tmp,'w') as z:
                    for key,(size,digest) in pin['members'].items():
                        with get(key) as src,z.open(key,'w') as dst:
                            shutil.copyfileobj(src,dst)
                tmp.replace(target)
                verify_subset(target)
            status[name]='VERIFIED_SUBSET'
        except Exception as exc:
            target.unlink(missing_ok=True)
            status[name]='BLOCKED: '+repr(exc)
        finally:
            tmp.unlink(missing_ok=True)
    if 'VERIFIED_SUBSET' in status.values():
        dest = output/NAME
        with zipfile.ZipFile(dest.with_suffix('.part'),'w') as z:
            for name,value in status.items():
                if value=='VERIFIED_SUBSET':
                    z.write(stage/subset(name),subset(name))
            z.writestr('MANIFEST.json',json.dumps(dict(status=status,pins=PINS)))
        dest.with_suffix('.part').replace(dest)
    return status
