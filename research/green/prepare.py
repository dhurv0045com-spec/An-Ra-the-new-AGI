"""Build the isolated pinned import tree, without editing the benchmark checkout."""
import io, json, os, subprocess, sys, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'research/magneto-validation/campaign'
PINS={"palantiri":"4d6d8d2ae64e74e622076dec22ed6872b242ae75","gauntlet":"d78c595747c3ffb8650114da50a9e1fbb0a4dc5f","Elendril":"0bd08a0660085fd5a31a0f48784a6460dbd82c69","hitchhiker":"2ee42f3744169725c7a7cc15c413cfc2e2841230"}
def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT)
def prepare(dst):
    dst.mkdir(exist_ok=True,parents=True)
    for key in ('gauntlet','Elendril'):
        sha=PINS[key]
        if subprocess.run(['git','cat-file','-e',sha+'^{commit}'],cwd=ROOT,stderr=subprocess.DEVNULL).returncode:
            git('fetch','--depth=1','origin',sha)
        assert git('rev-parse',sha).decode().strip()==sha
    for folder in ('planthir','palantiri','planter'):
        path='anra_v5/'+folder
        if git('rev-parse','HEAD:'+path).decode().strip()!=TREES[folder]:
            raise RuntimeError('Platform tree mismatch '+folder)
    with zipfile.ZipFile(io.BytesIO(git('archive','--format=zip',PINS['gauntlet'],'gauntlet'))) as z:
        z.extractall(dst)
    sys.path.insert(0,str(BASE))
    import x6_source
    x6_source.REV=PINS['Elendril']
    for name,data in x6_source.sources().items():
        p=dst/name
        p.parent.mkdir(exist_ok=True,parents=True)
        p.write_bytes(data)
    import x7_source
    x7_source.install(dst)
    print('GREEN pinned dependencies',PINS,flush=True)
TREES={"planthir":"16b344ca415563533563694d6dd2f04349b986d0","palantiri":"00093a9fc23a38c26908001c1e9cc8188545a913","planter":"7cc7e755baeddf8e5fad69dcf5e899f07485fe6d"}
if __name__=='__main__':
    prepare(Path(sys.argv[1]).resolve())
