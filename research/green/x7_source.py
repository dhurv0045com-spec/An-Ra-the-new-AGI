"""Install pinned X7B sources into an isolated X6 runtime closure."""
from pathlib import Path
import subprocess
import re
import x6_source
REV='0bd08a0660085fd5a31a0f48784a6460dbd82c69'

def install(dst):
    dst=Path(dst)
    files=x6_source.sources()
    for path in ('experiments/x7/models.py','experiments/x7/objectives.py','experiments/x7b/models.py'):
        src=subprocess.check_output(['git','show',f'{REV}:{path}'],cwd=x6_source.ROOT).decode('utf-8-sig')
        for root in ('anra_v5','experiments','v5_contracts','v5_model','v5_checkpointing'):
            src=re.sub(r'(?m)^(\s*from )'+root+r'(?=[.\s])',r'\g<1>x6vend.'+root,src)
            src=re.sub(r'(?m)^(\s*import )'+root+r'(?=[.\s,]|$)',r'\g<1>x6vend.'+root,src)
        files['x6vend/'+path]=src.encode()
        files['x6vend/'+str(Path(path).parent).replace('\\','/')+'/__init__.py']=b''
    for name, data in files.items():
        path=dst/name; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(data)
