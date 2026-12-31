"""Interactive CLI & stdlib HTTP Web Demo running cold on saved JANUS NOVA ONE weights (DIA-97)."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from .model import JanusNovaOne

HTML_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>JANUS NOVA ONE — Interactive Demo</title>
<style>
body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;max-width:860px;margin:2rem auto;padding:0 1rem}
h1{color:#38bdf8} textarea,button{font-family:monospace;border-radius:8px;border:1px solid #334155}
textarea{width:100%;height:130px;background:#1e293b;color:#f8fafc;padding:10px}
button{background:#0f766e;color:#fff;padding:10px 18px;cursor:pointer;margin-top:8px}
pre{background:#020617;padding:14px;border-radius:8px;overflow:auto;color:#a7f3d0}
</style></head><body>
<h1>JANUS NOVA ONE — Live Checkpoint Demo</h1>
<p>Runs real cold-loaded PyTorch + algebraic/Bayesian/VI inference (zero hardcoded answers).</p>
<textarea id="payload">{"x_tr":[[0,0,0,0],[1,0,0,0],[0,1,0,0],[1,1,0,0],[0,0,1,0],[1,0,1,0],[0,1,1,0],[1,1,1,0],[0,0,0,1],[1,0,0,1],[0,1,0,1],[1,1,0,1],[0,0,1,1],[1,0,1,1],[0,1,1,1],[1,1,1,1]],"y_tr":[0,1,1,0,1,0,0,1,0,1,1,0,1,0,0,1],"x_q":[[1,1,1,0],[0,1,0,1]]}</textarea><br>
<button onclick="run('/api/predict')">Predict &amp; Explain</button>
<button onclick="run('/api/uncertainty')">Evaluate Uncertainty</button>
<button onclick="runPlan()">Run Key-Door Plan (VI)</button>
<pre id="out">Click a button to query the live model...</pre>
<script>
async function run(ep){
  const r = await fetch(ep,{method:'POST',headers:{'Content-Type':'application/json'},body:document.getElementById('payload').value});
  document.getElementById('out').textContent = JSON.stringify(await r.json(),null,2);
}
async function runPlan(){
  const r = await fetch('/api/plan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({n_states:4,n_actions:2,start_state:0,transitions:[[0,0,1,0.0],[1,1,2,0.0],[2,0,3,1.0],[0,1,0,0.0]]})});
  document.getElementById('out').textContent = JSON.stringify(await r.json(),null,2);
}
</script></body></html>"""


def handle_api(model: JanusNovaOne, path: str, body: dict[str, Any]) -> dict[str, Any]:
    if path == "/api/info":
        return {"version": model.config.version, "params": model.router.parameter_count(), "training_meta": model.training_meta, "memory_slots": len(model.memory.slots)}
    if path == "/api/predict":
        res = model.reason(np.asarray(body["x_tr"]), np.asarray(body["y_tr"]), np.asarray(body["x_q"]))
        neural = dict(res.get("neural", {}))
        if "wire_probs" in neural:
            neural["wire_probs"] = [round(float(v), 4) for v in neural["wire_probs"]]
        return {
            "probs": [round(float(v), 4) for v in res["p"]],
            "abstain": bool(res.get("abstain", False)),
            "source": str(res.get("source", "")),
            "w_null": round(float(res.get("w_null", 0.0)), 4),
            "neural": neural,
        }
    if path == "/api/uncertainty":
        return model.evaluate_uncertainty(np.asarray(body["x_tr"]), np.asarray(body["y_tr"]), np.asarray(body.get("x_q", body["x_tr"][:4])))
    if path == "/api/propose":
        return model.propose_experiment(
            np.asarray(body["candidates"]), np.asarray(body["x_obs"]), np.asarray(body["y_obs"]),
            costs=None if "costs" not in body else np.asarray(body["costs"]),
        )
    if path == "/api/plan":
        return model.plan(
            n_states=int(body["n_states"]), n_actions=int(body["n_actions"]),
            start_state=int(body["start_state"]),
            transitions=[tuple(t) for t in body.get("transitions", [])],
        )
    return {"error": f"Unknown endpoint: {path}"}


def run_cli_demo(model: JanusNovaOne) -> dict[str, Any]:
    """Run a quick live self-demonstration across reasoning, null abstention, active EIG, and VI planning."""
    rng = np.random.default_rng(97)
    x = rng.integers(0, 2, size=(48, 24))
    y = x[:, 3] ^ x[:, 11] ^ x[:, 19] ^ x[:, 22]
    xq = rng.integers(0, 2, size=(8, 24))
    yq = xq[:, 3] ^ xq[:, 11] ^ xq[:, 19] ^ xq[:, 22]
    rp = model.reason(x, y, xq)
    acc = float(np.mean((np.asarray(rp["p"]) >= 0.5).astype(int) == yq)) * 100.0

    y_null = rng.integers(0, 2, size=48)
    ru = model.evaluate_uncertainty(x, y_null, xq)
    rp_eig = model.propose_experiment(xq.astype(float), x[:16].astype(float), y[:16].astype(float))
    r_plan = model.plan(n_states=4, n_actions=2, start_state=0, transitions=[(0, 0, 1, 0.0), (1, 1, 2, 0.0), (2, 0, 3, 1.0)])
    return {
        "version": model.config.version,
        "parity4_d24_acc_pct": round(acc, 2),
        "parity4_source": rp["source"],
        "null_d24_abstain": ru["abstain"],
        "null_d24_w_null": ru["w_null"],
        "proposed_experiment_idx": rp_eig["best_index"],
        "plan_best_action": r_plan["best_action"],
        "plan_start_value": r_plan["start_value"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--mode", choices=("cli", "serve"), default="cli")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    model = JanusNovaOne.load(args.checkpoint)
    if args.mode == "cli":
        print(json.dumps(run_cli_demo(model), indent=2))
        return

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/":
                b = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(b)
            elif self.path == "/api/info":
                b = json.dumps(handle_api(model, "/api/info", {})).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            resp = handle_api(model, self.path, body)
            b = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    print(f"Serving JANUS NOVA ONE ({model.config.version}) at http://127.0.0.1:{args.port}", flush=True)
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
