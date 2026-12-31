"""Build demo WebAssembly kernels AFTER training. IDs and inputs are never features."""

from tool_registry import BASE


def module(source, dest):
    import wasmtime

    # Map bytes safely for ASCII separators and leave other UTF-8 bytes intact.
    lo, hi = source if isinstance(source, tuple) else (source, source)
    rewrite = "local.get $c" if dest is None else f"i32.const {dest}"
    update = "(br $next)" if dest is None else f"(local.set $c {rewrite})"
    wat = f"""(module
    (memory (export "memory") 1 1)
    (func (export "transform") (param $n i32) (result i32)
    (local $i i32) (local $j i32) (local $c i32)
    (block $end (loop $next
      (br_if $end (i32.ge_u (local.get $i) (local.get $n)))
      (local.set $c (i32.load8_u (local.get $i)))
      (local.set $i (i32.add (local.get $i) (i32.const 1)))
      (if (i32.and (i32.ge_u (local.get $c) (i32.const {lo}))
                   (i32.le_u (local.get $c) (i32.const {hi}))) (then {update}))
      (i32.store8 offset=2048 (local.get $j) (local.get $c))
      (local.set $j (i32.add (local.get $j) (i32.const 1)))
      br $next))
    local.get $j))"""
    return bytes(wasmtime.wat2wasm(wat))


def build(path, spec):
    path.mkdir(exist_ok=True, parents=True)
    for name, args in spec.items():
        (path / (name + ".wasm")).write_bytes(module(*args))


DEMO = {
    "spaces_to_hyphens": (32, 45),
    "dots_to_underscores": (46, 95),
    "strip_digits": ((48, 57), None),
    "underscores_to_spaces": (95, 32),
    "remove_hash": (35, None),
}
if __name__ == "__main__":
    build(BASE / "Toolbox", DEMO)
