"""Verify the offline notebook payload and execute the actual canary in a clean directory."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

def verify(notebook):
    cells=json.loads(Path(notebook).read_text(encoding="utf-8"))["cells"]
    for i,cell in enumerate(cells):
        if cell["cell_type"]=="code": compile("".join(cell["source"]),f"cell{i}","exec")
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        root=tmp/"source"
        bootstrap="".join(cells[2]["source"]).replace("'/kaggle/working/hexcore_source'",repr(str(root)))
        env=os.environ.copy()
        script=tmp/"unpack.py"
        script.write_text(bootstrap,encoding="utf-8")
        subprocess.run([sys.executable,str(script)],cwd=tmp,check=True,env=env)
        source=root/"research/hexcore-grand-validation"
        env["PYTHONPATH"]=os.pathsep.join(map(str,(source,root)))
        subprocess.run([sys.executable,str(source/"qualification.py")],cwd=root,env=env,check=True)
        script.write_text("""from pathlib import Path
from anra_v5.planthir.archives import export_session_archives,verify_session_archive
from anra_v5.planthir.custody import ConfirmLock
p=Path('qualification.json')
p.write_text('{}')
lock=ConfirmLock('seal.json')
lock.seal(['control','treatment'])
assert not lock.unlock_if_ready(['control'])['unlocked']
r=export_session_archives('.', 'delivery',prefix='TEST',full_files={'qualification.json':p},include_v6_manifest=True)
for archive in r['archives'].values(): verify_session_archive(archive)
""",encoding="utf-8")
        subprocess.run([sys.executable,str(script)],cwd=tmp,env=env,check=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("notebook",type=Path)
    verify(p.parse_args().notebook)
