"""Local Janus checkpoint comparison. Run python -m tools.nova12_lab."""

import argparse
import json
import threading
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

from janus_nova_two.archive import ARCHIVE, Campaign, check
from tools.nova12_probes import panels


class Lab:
    def __init__(self, archive):
        self.campaign = Campaign(archive)
        self.models = OrderedDict()
        self.lock = threading.Lock()
        self.samples = panels()

    def catalog(self):
        return {
            "models": {
                k: {"params": r["param_count"], "arch": r["arch"], "sham": r["sham"]}
                for k, r in self.campaign.jobs.items()
            },
            "examples": {
                k: [{"prompt": e["prompt"], "choices": e["candidates"]} for e in rows]
                for k, rows in self.samples.items()
            },
        }

    def score(self, body):
        check(isinstance(body, dict), "Expected a JSON object")
        keys = body.get("models")
        check(
            isinstance(keys, list)
            and len(keys) == 2
            and all(isinstance(k, str) and k in self.campaign.jobs for k in keys),
            "Choose two checkpoints",
        )
        prompt, choices = body.get("prompt"), body.get("choices")
        check(
            isinstance(prompt, str) and prompt.strip() and len(prompt.encode()) <= 223,
            "Use 1–223 prompt bytes",
        )
        check(
            isinstance(choices, list)
            and 2 <= len(choices) <= 8
            and all(
                isinstance(c, str) and c.strip() and len(c.encode()) <= 31
                for c in choices
            )
            and len(set(choices)) == len(choices),
            "Use 2–8 distinct options of 1–31 bytes each",
        )
        gold = next(
            (
                e["gold"]
                for rows in self.samples.values()
                for e in rows
                if e["prompt"] == prompt and list(e["candidates"]) == choices
            ),
            None,
        )
        rows = []
        with self.lock:
            for k in keys:
                if k not in self.models:
                    if len(self.models) >= 2:
                        self.models.popitem(last=False)
                    self.models[k] = self.campaign.load(k)
                self.models.move_to_end(k)
                m = self.models[k]

                scores = m.score_choices([prompt], [choices])[0]
                row = {"model": k, "scores": scores}
                if (
                    body.get("ablate") is True
                    and self.campaign.jobs[k]["arch"] == "nova2"
                ):
                    try:
                        m.set_ablation("zero_kv_memory")
                        row["off"] = m.score_choices([prompt], [choices])[0]
                    finally:
                        m.set_ablation(None)
                rows.append(row)
                del m
        return {"gold": gold, "rows": rows}


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, payload):
        html = isinstance(payload, bytes)
        data = payload if html else json.dumps(payload, allow_nan=False).encode()
        self.send_response(code)
        self.send_header(
            "Content-Type",
            ("text/html" if html else "application/json") + "; charset=utf-8",
        )
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        host = f"127.0.0.1:{self.server.server_port}"
        return (
            self.headers.get("Host") == host
            and self.headers.get("Origin", "http://" + host) == "http://" + host
        )

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        if self.path == "/":
            return self.reply(200, Path(__file__).with_suffix(".html").read_bytes())
        if self.path == "/catalog":
            return self.reply(200, self.server.lab.catalog())
        self.send_error(404)

    def do_POST(self):
        if not self.allowed():
            return self.send_error(403)
        if self.path != "/score":
            return self.send_error(404)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            check(
                self.headers.get_content_type() == "application/json" and 0 < n <= 8192,
                "Invalid request",
            )
            result = self.server.lab.score(json.loads(self.rfile.read(n)))
        except (ValueError, RecursionError) as exc:
            return self.reply(400, {"error": str(exc)})
        self.reply(200, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--port", type=int, default=8712)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.lab = Lab(args.archive)
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if args.open:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    main()
