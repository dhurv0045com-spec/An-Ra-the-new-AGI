"""Run every packaged notebook cell offline in smoke mode."""
from pathlib import Path
import json,os,sys
folder=Path(__file__).parent.resolve()
notebook=folder.parent/"XAVIER18_BALAH_20M_KAGGLE.ipynb"
target=Path(sys.argv[1]).resolve()
target.mkdir(parents=True,exist_ok=True)
os.chdir(target)
scope={}
for cell in json.loads(notebook.read_text(encoding="utf8"))["cells"]:
    if cell["cell_type"]=="code":
        print("Executing",cell["id"],flush=True)
        text="".join(cell["source"]).replace('MODE = "full"','MODE = "smoke"')
        exec(compile(text,cell["id"],"exec"),scope)
assert scope["summary"]["plan"]["mode"]=="smoke"
assert (scope["output"]/"XAVIER18_RESULTS.zip").is_file()
print("All cells passed")
