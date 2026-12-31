import sys,os,json
from pathlib import Path
book=Path(__file__).resolve().parents[1]/"XAVIER19_FULL_20M_50M_OFFLINE.ipynb"
dest=Path(sys.argv[1]).resolve()
dest.mkdir(parents=True,exist_ok=True)
os.chdir(dest)
context={}
for c in json.loads(book.read_text(encoding="utf8"))["cells"]:
    if c["cell_type"]=="code":
        print("Running",c["id"],flush=True)
        code="".join(c["source"]).replace('MODE = "full"','MODE = "smoke"')
        exec(compile(code,c["id"],"exec"),context)
assert len(context["summary"]["rows"])==6
print("All packaged cells passed")
