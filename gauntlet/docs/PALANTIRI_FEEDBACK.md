# PALANTIRI FEEDBACK (from GAUNTLET v1.0 Integration)

1. **`measure_process_memory_bytes()` worked reliably on Windows** via `psutil`, returning `(cur, peak, "psutil")`. Documenting the 3-tuple return clearly in `agent.md` avoids type surprises.
2. **Level-7 runtime shields (`validate_byte_decoder_resilience`, `validate_fp16_autocast_forward_backward`, `validate_end_to_end_lifecycle`, `dump_json_safe`) integrated cleanly** with zero modifications to `anra_v5/planthir/`.
3. **Recommended upstream Palantiri addition (optional future upgrade):**
   - Expose a generic `CheckpointCatalog.inspect_pt_file(path)` helper for standalone `.pt` files outside `CheckpointStore` directory trees.
   - Expose `ConfirmLock.log_access(...)` natively inside `custody.py` so sealed panel audits do not need a thin wrapper.
