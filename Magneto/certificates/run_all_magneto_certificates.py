#!/usr/bin/env python3
"""
Master Runner for HEXCORE Project First Principles (Magneto) Proof Certificates.

Executes all 4 exact-rational / finite-domain proof certificate suites
(M-THM-01 through M-THM-15, M-IMP-01 through M-IMP-06, and Self-Challenges SC-01..SC-11),
checks zero discrepancies, and writes deterministic verification receipts to:
  Magneto/certificates/magneto_certificate_results.json
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Dict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import cert_01_computational_knowledge_and_learnability as cert_01
import cert_02_unified_kernel_and_compatibility as cert_02
import cert_03_cumulative_learning_and_generalization as cert_03
import cert_04_thinking_memory_efficiency_and_gauntlet as cert_04
import cert_05_adversarial_self_challenge_and_neural_bridge as cert_05
import cert_06_latent_lifting_pomdp_conjugacy_and_allocation as cert_06
import cert_07_homomorphism_noisy_lifting_calibrated_voc_and_multidomain as cert_07
import cert_08_length_invariance_addressing_and_graph_executors as cert_08
import cert_09_continual_identity_stability_stopping_and_supervision as cert_09


def main() -> None:
    t0 = time.perf_counter()
    suites = [
        cert_01.run_all(),
        cert_02.run_all(),
        cert_03.run_all(),
        cert_04.run_all(),
        cert_05.run_all(),
        cert_06.run_all(),
        cert_07.run_all(),
        cert_08.run_all(),
        cert_09.run_all(),
    ]
    elapsed_sec = round(time.perf_counter() - t0, 4)

    all_results = [r for s in suites for r in s["results"]]
    total_theorems = len(all_results)
    verified_count = sum(1 for r in all_results if r["status"] == "VERIFIED")
    all_ok = all(s["all_verified"] for s in suites) and (verified_count == total_theorems)

    deterministic_body = {
        "program": "HEXCORE_PROJECT_FIRST_PRINCIPLES_MAGNETO",
        "schema_version": "magneto-certificates-v1.0",
        "suites_passed": sum(1 for s in suites if s["all_verified"]),
        "suites_total": len(suites),
        "theorems_verified": verified_count,
        "theorems_total": total_theorems,
        "all_verified": all_ok,
        "suites": suites,
    }
    canonical = json.dumps(deterministic_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload: Dict = {
        **deterministic_body,
        "elapsed_sec": elapsed_sec,
        "sha256_receipt": hashlib.sha256(canonical).hexdigest(),
    }

    out_path = os.path.join(SCRIPT_DIR, "magneto_certificate_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    print(
        f"[MAGNETO CERTIFICATES] {verified_count}/{total_theorems} theorems verified "
        f"across {payload['suites_passed']}/{payload['suites_total']} suites "
        f"in {elapsed_sec:.4f}s | sha256={payload['sha256_receipt'][:16]}..."
    )
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
