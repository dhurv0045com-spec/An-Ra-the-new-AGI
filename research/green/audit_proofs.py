"""Re-execute the finite C4 and Generation C theorem fixtures in isolation."""
import hashlib,json,shutil,subprocess,sys,tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
paths=sorted([*root.glob("gen_c_v*/proof*.py"),*root.glob("c4_priorities_and_retention/proof*.py")])
assert len(paths)==8
audit={}
with tempfile.TemporaryDirectory() as tmp:
    for path in paths:
        p=Path(tmp)/path.name
        shutil.copyfile(path,p)
        subprocess.run([sys.executable,'-I',str(p)],cwd=tmp,check=True,stdout=subprocess.DEVNULL,timeout=180)
        result=json.loads(p.with_suffix('.json').read_bytes())
        reference=json.loads(path.with_suffix('.json').read_bytes())
        audit[path.relative_to(root).as_posix()]=dict(script_sha256=hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest(),
            assertions='PASS',matches_saved_json=result==reference,keys=list(result) if isinstance(result,dict) else len(result))
        print(path.name,result==reference,flush=True)
Path(__file__).with_name('proof_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
