"""Discover local unary tools. The registry never loads Python from the selected folder."""

import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.home() / ".cache/xavier-desk/discovery"))
PROBES = (
    "",
    "  MiX-ed  Name_7!  ",
    "Åé goß",
    "AbCz_09",
    "A.B-C",
    "Q   8",
    " x/Y ",
    "(42)",
    "東京",
    " a @ + #",
    "x\ty",
)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, ensure_ascii=True).encode()).hexdigest()


@dataclass
class Tool:
    name: str
    identity: str
    run: object
    examples: tuple

    def __call__(self, values):
        vals = tuple(self.run(tuple(values)))
        if len(vals) != len(values) or any(
            type(v) is not str or len(v.encode("utf8")) > 1024 or "\x00" in v
            for v in vals
        ):
            raise ValueError("Invalid output")
        return vals


def wasm_runner(blob):
    import wasmtime as w

    if len(blob) > 65536:
        raise ValueError("Module too large")
    cfg = w.Config()
    cfg.consume_fuel = True
    cfg.wasm_threads = False
    engine = w.Engine(cfg)
    module = w.Module(engine, blob)
    if module.imports:
        raise ValueError("External imports are disabled")

    def one(s):
        buf = s.encode("utf8")
        if len(buf) > 1024:
            raise ValueError("Input too long")
        with w.Store(engine) as store:
            store.set_limits(
                memory_size=65536, table_elements=64, instances=1, tables=1, memories=1
            )
            store.set_fuel(100000)
            exports = w.Instance(store, module, []).exports(store)
            mem = exports["memory"]
            fn = exports["transform"]
            if not isinstance(mem, w.Memory) or not isinstance(fn, w.Func):
                raise ValueError("Missing interface")
            mem.write(store, buf, 0)
            size = fn(store, len(buf))
            if type(size) is not int or not 0 <= size <= 1024:
                raise ValueError("Bad output length")
            return bytes(mem.read(store, 2048, 2048 + size)).decode("utf8")

    return lambda values: tuple(one(s) for s in values)


class Registry:
    def __init__(self, folder=None, arrow=True):
        self.tools = {}
        self.rejected = {}
        self.folder = Path(folder) if folder else BASE / "Toolbox"
        if arrow:
            for name in sorted(pc.list_functions()):
                f = pc.get_function(name)
                if (
                    f.kind != "scalar"
                    or f.arity != 1
                    or "(string) -> string" not in str(f.kernels)
                    or f._doc.options_required
                ):
                    continue

                def apply(values, n=name):
                    return pc.call_function(
                        n, [pa.array(values, type=pa.string())]
                    ).to_pylist()

                self.add("arrow." + name, apply, pa.__version__)
        if self.folder.exists():
            from workspace import unsafe

            if unsafe(self.folder):
                raise ValueError("Expected a regular toolbox")
            candidates = sorted(self.folder.glob("*.wasm"))
            if len(candidates) > 24:
                raise ValueError("Maximum 24 WebAssembly tools")
            for file in candidates:
                try:
                    if (
                        unsafe(file)
                        or not file.is_file()
                        or file.stat().st_size > 65536
                        or not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", file.stem)
                    ):
                        raise ValueError("Invalid plugin file")
                    payload = file.read_bytes()
                    self.add(
                        "wasm." + file.stem,
                        wasm_runner(payload),
                        hashlib.sha256(payload).hexdigest(),
                    )
                except Exception as exc:
                    self.rejected[file.name] = type(exc).__name__

    def add(self, name, run, version):
        try:
            tool = Tool(name, "", run, ())
            values = tool(PROBES)
            if (
                values != tuple(reversed(tool(tuple(reversed(PROBES)))))
                or values == PROBES
            ):
                raise ValueError("Unstable or no measured change")
            tool.identity = fingerprint((name, version, PROBES, values))
            tool.examples = values
            self.tools[name] = tool
        except Exception as exc:
            self.rejected[name] = type(exc).__name__

    def signature(self, path):
        return [self.tools[key].identity for key in path]

    def apply(self, path, inputs):
        out = tuple(inputs)
        for key in path:
            out = self.tools[key](out)
        return out
