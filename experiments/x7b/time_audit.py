"""Reconstruct two-lane wave timing from the original Kaggle export's inner ZIP timestamps."""
from datetime import datetime
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from experiments.x7.custody import write_json
from experiments.x7.design import registry


def audit(path):
    with ZipFile(path) as src:
        member, = [n for n in src.namelist() if n.endswith("/X7_ANALYSIS.zip")]
        raw = src.read(member)
    with ZipFile(BytesIO(raw)) as z:
        read=lambda n:json.loads(z.read(n))
        stamp=lambda n:datetime(*z.getinfo(n).date_time)
        origin=stamp("X7_VOLUME.json")
        clock=lambda n:(stamp(n)-origin).total_seconds()
        end=clock("FINAL_STATUS.json")
        queue=read("queue.json")["status"]
        run=[j.id for j in registry() if queue[j.id] in {"COMPLETE","DEFERRED_TIME"}]
        waves=[]; idle=0; train=0; iteration=0; residency=0;sizes=[]
        start=0
        for off in range(0,len(run),2):
            members=run[off:off+2];stops=[];jobs=[]
            for job in members:
                complete=queue[job]=="COMPLETE"
                stop=clock(job+("/receipt.json" if complete else "/checkpoint.json"))
                row=dict(id=job,terminal_seconds=stop,until_dev0_seconds=clock(job+"/dev-0.json")-start)
                if complete:
                    state=read(job+"/receipt.json")["state"]
                    size=read(job+"/checkpoint.json")["size"];sizes.append(size)
                    ts=state["compute_seconds"]; its=state["worker_seconds"]
                    row.update(compute_seconds=ts,iteration_seconds=its,estimated_wall_seconds=stop-start,
                               residual_seconds=stop-start-its)
                    train+=ts;iteration+=its;residency+=stop-start
                jobs.append(row);stops.append(stop)
            idle+=abs(stops[0]-stops[1])
            waves.append(dict(estimated_start=start,jobs=jobs,completion_gap_seconds=abs(stops[0]-stops[1])))
            start=max(stops)
        return dict(inner_zip_timestamp_resolution_seconds=2,observed_volume_window_seconds=end,
                    effective_notebook_limit_minutes=285,paired_completion_gap_seconds=idle,
                    aggregate_completed_compute_seconds=train,aggregate_completed_iteration_seconds=iteration,
                    estimated_completed_residency_seconds=residency,completed_residual_seconds=residency-iteration,
                    median_s20_checkpoint_bytes=sorted(sizes)[len(sizes)//2],waves=waves)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("volume");p.add_argument("output");a=p.parse_args()
    write_json(Path(a.output),audit(a.volume))

