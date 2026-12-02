import concurrent.futures

from experiments.x7 import campaign as runner
from experiments.x7.custody import write_json, digest
from experiments.x7.design import Job
from experiments.x7.release import publish


class ImmediatePool:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def submit(self, worker, *args):
        future = concurrent.futures.Future()
        try:
            future.set_result(worker(*args))
        except Exception as error:
            future.set_exception(error)
        return future


def test_two_lanes_peer_failure_and_incremental_resume(tmp_path, monkeypatch):
    import hashlib

    jobs = [Job("S4", x, 7, updates=4) for x in ("one", "two")]
    monkeypatch.setattr(runner, "registry", lambda: jobs)
    monkeypatch.setattr(runner.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(runner.torch.cuda, "get_device_name", lambda i: "Tesla T4")
    monkeypatch.setattr(runner.concurrent.futures, "ProcessPoolExecutor", ImmediatePool)
    monkeypatch.setattr(runner, "select_objective", lambda *args: "pure-ce")
    calls = []

    def worker(spec, jid, root, inputs, device, *args):
        calls.append((jid, device))
        if len(calls) == 1:
            raise RuntimeError("injected worker interruption")
        fold = root / jid
        fold.mkdir(exist_ok=True)
        content = b"test immutable storage"
        h = hashlib.sha256(content).hexdigest()
        (fold / (h + ".pt")).write_bytes(content)
        key = digest(spec)
        write_json(
            fold / "checkpoint.json",
            dict(file=h + ".pt", size=len(content), sha256=h, step=4, spec=key),
        )
        write_json(
            fold / "receipt.json",
            dict(id=jid, spec=spec, spec_sha256=key, checkpoint=h, state=dict(step=4)),
        )
        return "COMPLETE"

    monkeypatch.setattr(runner, "run_job", worker)

    def session(name, prior):
        root = tmp_path / name
        root.mkdir()
        write_json(root / "T4_PROFILE.json", dict(source="fixture", status="PASS"))
        r = runner.campaign(root, prior, None, 1, "fixture")
        publish(root)
        return r

    first = session("first", [])
    assert first["completed"] == 1 and first["status"] == "PARTIAL"
    assert first["errors"] and {lane for _, lane in calls} == {"cuda:0", "cuda:1"}
    second = session("second", [tmp_path / "first"])
    assert second["completed"] == 2 and not second["errors"]
    assert [jid for jid, _ in calls].count(jobs[1].id) == 1
