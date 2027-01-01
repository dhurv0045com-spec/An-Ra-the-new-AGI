"""Execute exactly the generated cells, overriding only the run controls and workspace."""
import json, os, sys, zipfile
from pathlib import Path
from build import book

directory = Path(sys.argv[1]).resolve()
directory.mkdir(exist_ok=True,parents=True)
os.chdir(directory)
env={}
for cell in json.loads(book.read_bytes())["cells"]:
    if cell["cell_type"]=="code":
        print(cell["id"],flush=True)
        exec(compile("".join(cell["source"]),cell["id"],"exec"),env)
        if cell["id"]=="config":
            mode=sys.argv[2] if len(sys.argv)>2 else "smoke"
            env.update(MODE=mode,BASE=directory,ROOT=directory/("X21_"+mode))
for f in (env["ROOT"]/"XAVIER21_RESULTS.zip",env["archive"]):
    with zipfile.ZipFile(f) as z:
        assert z.testzip() is None
        print("Verified",f,len(z.namelist()))
