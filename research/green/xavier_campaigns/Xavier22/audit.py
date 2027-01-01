"""Standalone audit of Xavier 22 model ZIPs or a lightweight report. No PyTorch needed."""
import hashlib,io,json,sys,zipfile
from pathlib import Path
from statistics import mean

OLD = ("native","logic","binding","graph","strings")
NEW = ("causal","tools","language","shift","trust")


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def audit(path):
    with zipfile.ZipFile(path) as archive:
        require(len(archive.namelist())==len(set(archive.namelist())),"duplicate archive names")
        models = "XAVIER22_RESULTS.zip" in archive.namelist()
        z = zipfile.ZipFile(io.BytesIO(archive.read("XAVIER22_RESULTS.zip"))) if models else archive
        require(z.testzip() is None,"reports CRC")
        def read(name):
            return json.loads(z.read(name))
        plan = read("plan.json")
        mode = plan["mode"]
        expected = {"full":[23000,34500,57500,69000,80000],"pilot":[400,720,1120,1440,1600],
                    "smoke":[20,40,60,80,100]}[mode]
        seeds = (2003,2011,2017) if mode=="full" else (2003,)
        cohort = [(i,"x22") for i in seeds]+([(2003,"x21")] if mode=="full" else [])
        require(plan["steps"]==expected and plan["batch"]==48,"budget")
        require(read("STATUS.json")["completed"],"partial")
        summary = read("SUMMARY.json")
        weights = read("WEIGHTS.json")
        inventory = {"linear.pt","janus.pt","temporal.pt","messages.pt"}
        for seed,recipe in cohort:
            for size in (20,50):
                folder = f"x22-{size}-{seed}/{recipe}/"
                inventory.update(folder+k+".pt" for k in ("last","protected","policy"))
                if recipe=="x22":
                    inventory.add(folder+"fallback.pt")
        require(set(weights)==inventory,"weight inventory mismatch")
        require(read("STATUS.json").get("consolidation"),"incomplete consolidation")
        for filename in ("CSV_TASKS.json","SKILLS.json","janus.json","temporal.json","messages.json"):
            require(bool(read(filename)),filename)
        for key in ("selfcheck","v4","ivil"):
            require(read(f"calibration/{key}.json")["passed"],key)
        if models:
            for script in ("predict.py","repair.py","fallback.py"):
                compile(archive.read(script),script,"exec")
            for f in ("WEIGHTS.json","STATUS.json","plan.json","SUMMARY.json"):
                require(archive.read(f)==z.read(f),"cross-archive mismatch")
            h = hashlib.sha256()
            for name in sorted(s for s in archive.namelist() if s.startswith("runtime/") and s.endswith(".py")):
                h.update(name[8:].encode())
                h.update(archive.read(name).decode("utf-8-sig").replace("\r\n","\n").encode())
            require(h.hexdigest()==plan["source"],"runtime digest")
            for f,item in weights.items():
                require(archive.getinfo(f).file_size==item["size"],"model size")
                h = hashlib.sha256()
                with archive.open(f) as inp:
                    for block in iter(lambda:inp.read(1048576),b""):
                        h.update(block)
                require(h.hexdigest()==item["sha256"],"weight hash")
        for seed,recipe in cohort:
            extra = read(f"extra-{seed}-{recipe}.json")
            require(extra["n"]==(16 if mode=="smoke" else 512),"fresh sample size")
            streams = []
            for size in (20,50):
                prefix = f"x22-{size}-{seed}/{recipe}/"
                if recipe=="x22":
                    fallback = read(prefix+"fallback.json")
                    require(fallback["parent"]==read(prefix+"last.json")["weights"],"fallback parent")
                    for task in OLD+NEW:
                        pick = fallback["tasks"][task]
                        require(pick["selected"]==pick["test"]["candidate" if pick["adopted"] else "base"],"fallback choice")
                post = read(prefix+"retested.json")
                for case_set in ("last","replication"):
                    for task in OLD+NEW:
                        if task!="tools":
                            require(post[case_set]["domains"][task]==extra["receipts"][str(size)][case_set]["domains"][task],"off-target regression")
                patch = read(prefix+"policy.json")
                require(patch["parent"]==read(prefix+"last.json")["weights"],"wrong patch base")
                expected_policy = patch["holdout_candidate"] if patch["adopted"] else patch["holdout_before"]
                require(patch["holdout_selected"]==expected_policy and patch["model_replay"]==expected_policy["3"]["correct"],"head mismatch")
                rows = [r for r in summary["rows"] if (r["seed"],r["size"],r["recipe"])==(seed,size,recipe)]
                require(len(rows)==1,"unpaired")
                row = rows[0]
                d = read(prefix+"complete.json")
                require(extra["receipts"][str(size)]["fingerprint"]==d["last"],"stale fresh verdict")
                require(d["cfg"]["source"]==plan["source"] and d["step"]==expected[-1],"config")
                require(row["examples"]==48*expected[-1],"examples")
                require(read(prefix+"causal.json")["passed"],"causal")
                for stage in ("stage0","stage1"):
                    counts = read(prefix+stage+"/GAUNTLET_GPU_SCORECARD.json")["counts"]
                    require(counts["ADAPTER_ERROR"]==0,"adapter")
                require([r["step"] for r in d["curve"]]==expected,"milestones")
                streams.append([(r["counts"],r["stream"]) for r in d["curve"]])
                for j,r in enumerate(d["curve"]):
                    require(sum(r["counts"].values())==expected[j],"counts")
                    for key in ("standard","backbone","plain") if recipe=="x22" else ("standard","backbone"):
                        def exact(k):
                            stats = r[key][k]
                            require(len(stats["hits"])==stats["n"]==plan["n"],"case count")
                            require(sum(stats["hits"])==stats["correct"],"numerator")
                            return stats["correct"]/stats["n"]
                        require(abs(mean(exact(k) for k in OLD+NEW)-row[key][j]["balanced"])<1.e-7,"score")
                for key in ("last","protected"):
                    result = read(prefix+key+".json")
                    idx = -1 if key=="last" else expected.index(row["selected"])
                    require(result["cold_replay"] and result["weights"]==d[key],"reload")
                    require(result["standard"]==d["curve"][idx]["standard"],"cold scores")
            require(streams[0]==streams[1],"unmatched streams")
            st = read(f"stage2-{recipe}-{seed}/stage2.json")
            require(not st["has_adapter_error"] and not st["counts"]["FAIL"],"stage2")
        return dict(mode=mode,paired=len(cohort),examples_per_path=expected[-1]*48,
                    weights_verified=len(weights) if models else 0,means=summary["means"])


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
