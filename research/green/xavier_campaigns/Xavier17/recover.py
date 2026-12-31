# Recover the common pre-text checkpoint from the frozen base of the isolated model.
# Verify the recorded weight digest before writing the separate reference file.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import torch
sys.path.insert(0, str(source))
from xavier17 import load_model
from worker import fingerprint
from score import report
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.matmul.allow_tf32=False
for seed in read(output / "PLAN.json")["seeds"]:
    folder = output / f"x17-{seed}-isolated"
    before = read(folder / "boundary.json")
    checkpoint = torch.load(folder / "xavier17.pt", map_location="cpu", weights_only=True)
    checkpoint["model"] = {k: v for k, v in checkpoint["model"].items() if not k.startswith("text_transfer.")}
    cfg = checkpoint["cfg"]
    cfg.update(name=f"x17-{seed}-reference", regime="pre_text", steps=cfg["steps"] // 2)
    path = output / f"REFERENCE_{seed}.pt"
    tmp = path.with_suffix(".partial")
    torch.save(checkpoint, tmp)
    reference = load_model(tmp)
    if fingerprint(reference) != before["weights"]:
        raise ValueError("Reference weight mismatch")
    restored = report(reference, cfg["per"])
    if any(before[k] != v for k,v in restored.items()):
        raise ValueError("Reference score mismatch")
    tmp.replace(path)
    print("Verified pre-text reference", path)
    del checkpoint, reference
torch.cuda.empty_cache()
