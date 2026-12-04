"""Collect device observations outside model workers without synchronizing their CUDA streams."""
from contextlib import contextmanager
import subprocess
from threading import Event, Thread
import time
from uuid import uuid4

from experiments.x7.custody import write_json


@contextmanager
def sample_devices(root):
    stop = Event()
    record = {"interval_seconds":15,"samples":[],"errors":[]}
    def collect():
        while not stop.is_set():
            try:
                result = subprocess.run(["nvidia-smi","--query-gpu=index,utilization.gpu,memory.used,power.draw",
                                         "--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=5,check=True)
                record["samples"].append({"unix":time.time(),"rows":result.stdout.strip().splitlines()})
            except (OSError, subprocess.SubprocessError) as error:
                record["errors"].append(str(error))
                break
            stop.wait(15)
    thread = Thread(target=collect,daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
        write_json(root/("gpu-samples-"+uuid4().hex+".json"),record)
