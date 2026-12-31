"""Execute every notebook cell offline. Use a distinct output location and smoke budget."""
from pathlib import Path
import os, json, sys
book=Path(__file__).resolve().parent.parent/"XAVIER17_BALAH_20M_KAGGLE.ipynb"
target=Path(sys.argv[1]).resolve()
target.mkdir(parents=True,exist_ok=True)
os.chdir(target)
ns={}
for cell in json.loads(book.read_text(encoding="utf8"))["cells"]:
    if cell["cell_type"]=="code":
        print("Running",cell["id"],flush=True)
        source="".join(cell["source"]).replace('MODE = "full"','MODE = "smoke"')
        if len(sys.argv)>2 and cell["id"]=="x17-01":source=source.replace("RESUME = None","RESUME = "+repr(sys.argv[2]))
        exec(compile(source,cell["id"],"exec"),ns)
assert len(ns["panels"])==3 and all(p["cold_reload"] for p in ns["panels"])
print("All cells passed")
