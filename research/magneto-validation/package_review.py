"""Export a review bundle with Palantiri. Requires the pinned source and platform histories."""
from pathlib import Path
import sys, subprocess, json, hashlib, csv
from compile_plan import HERE, ROOT, SOURCE, PLATFORM

def git(*args, cwd=ROOT):
    return subprocess.check_output(["git",*args],cwd=cwd)

def inventory():
    files=git("diff","--name-only","7b6579e0",SOURCE).decode().splitlines()
    assert len(files)==165 and sum(p.startswith("Magneto/") for p in files)==21
    with (HERE/"inventory.csv").open("w",newline="",encoding="utf8") as stream:
        out=csv.writer(stream)
        out.writerow(["path","git_blob_sha256","review"])
        for p in files:
            target="README.md"
            if p.startswith("Magneto/"):
                target="certificates.md" if "reference_kernel" not in p else "README.md"
            elif p.startswith(("research/gen_c","notebooks/","tests/test_gen_c")):
                target="generations.md"
            elif p.startswith(("research/","training/","anra","tests/")):
                target="lineage.md"
            out.writerow([p,hashlib.sha256(git("show",SOURCE+":"+p)).hexdigest(),target])

if __name__=="__main__":
    platform,dest=map(lambda s:Path(s).resolve(),sys.argv[1:])
    assert git("rev-parse","HEAD",cwd=platform).decode().strip()==PLATFORM
    sys.path.insert(0,str(platform))
    from anra_v5.palantiri import export_session_archives,verify_session_archive
    inventory()
    files={p.name:p for p in HERE.iterdir() if p.is_file()}
    files["tests/test_gen_c_v4_pytorch_runtime.py"]=ROOT/"tests/test_gen_c_v4_pytorch_runtime.py"
    plan=json.loads((HERE/"development_plan.json").read_bytes())
    assert plan["scope"]["passed"] and plan["job_count"]==192 and not plan["confirm_nominees"]
    result=export_session_archives(HERE,dest,prefix="MAGNETO",full_files=files,
        summary_files={k:v for k,v in files.items() if k.endswith(".md")},
        source_commit=SOURCE,protocol_sha256=plan["protocol_sha256"],status="PARTIAL",include_v6_manifest=True)
    for name,path in result["archives"].items():
        report=verify_session_archive(path,expected_source_commit=SOURCE)
        print(name,path,str(report)[:200])
