"""Reference positive oracle and adversarial/shortcut negative-control policies."""

from __future__ import annotations

import random
import re
from typing import Any, Callable, Mapping, Sequence

from anra_v5.planthir.scoring import decode_generated_bytes

from gauntlet.contracts import AdapterCapabilities, SubjectManifest
from gauntlet.protocols.panels import solve_public_case

from .base import PredictionOutput, SubjectAdapter


class SymbolicPolicyAdapter(SubjectAdapter):
    """Wraps a deterministic public-prompt callable `(prompt, family) -> PredictionOutput | str`."""

    def __init__(
        self,
        subject_id: str,
        fn: Callable[[str], PredictionOutput | str],
        *,
        intended_claim: str = "Reference or control policy evaluation",
        is_fixture: bool = True,
        adapter_id: str = "symbolic-policy",
    ) -> None:
        self._fn = fn
        self.adapter_id = adapter_id
        manifest = SubjectManifest(
            subject_id=subject_id,
            subject_kind="model",
            intended_claim=intended_claim,
            model_id=subject_id,
            adapter_id=adapter_id,
            adapter_version=self.adapter_version,
            capabilities=AdapterCapabilities(can_generate=True),
            is_fixture=is_fixture,
            unknown_reasons={
                "checkpoint_sha256": "symbolic/rule policy has no neural weight tensor file",
                "training_exposure": "not applicable to non-learned symbolic policy",
            },
        )
        super().__init__(manifest)

    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        max_new_bytes: int = 48,
        use_persistent_state: bool = False,
        eval_steps_override: int | None = None,
    ) -> list[PredictionOutput]:
        out: list[PredictionOutput] = []
        for p in prompts:
            res = self._fn(str(p))
            if isinstance(res, PredictionOutput):
                out.append(res)
            else:
                txt = str(res)
                out.append(
                    PredictionOutput(
                        raw_text=txt,
                        terminated_by_eos=True,
                        valid_utf8=True,
                        generated_bytes=len(txt.encode("utf-8")),
                        confidence=0.99,
                    )
                )
        return out


class ExactOraclePolicy(SymbolicPolicyAdapter):
    """Truth-firewalled exact public symbolic oracle (proves panel solvability & 100% upper bound)."""

    def __init__(self) -> None:
        def _solve(prompt: str) -> PredictionOutput:
            op, payload = solve_public_case({"prompt": prompt})
            raw = f"{op}:{payload}" if payload else op
            return PredictionOutput(
                raw_text=raw,
                terminated_by_eos=True,
                valid_utf8=True,
                generated_bytes=len(raw.encode("utf-8")),
                confidence=1.0,
            )

        super().__init__(
            "gauntlet-exact-oracle-v1",
            _solve,
            intended_claim="Verify panel solvability via public-only exact symbolic oracle",
            is_fixture=True,
            adapter_id="exact-oracle-policy",
        )


class RandomBytePolicy(SymbolicPolicyAdapter):
    """Seeded random-byte / random-action baseline."""

    def __init__(self, seed: int = 1234) -> None:
        def _rand(_prompt: str) -> PredictionOutput:
            # Order-independent negative control, including the serial/batch parity probe.
            rng = random.Random(f"{int(seed)}-{_prompt}")
            op = rng.choice(["ANSWER", "ABSTAIN", "QUERY", "RETRIEVE"])
            payload = str(rng.randint(0, 99)) if op == "ANSWER" else ""
            raw = f"{op}:{payload}" if payload else op
            return PredictionOutput(
                raw_text=raw,
                terminated_by_eos=True,
                valid_utf8=True,
                generated_bytes=len(raw.encode("utf-8")),
                confidence=0.25,
            )

        super().__init__(
            f"gauntlet-random-policy-s{seed}",
            _rand,
            intended_claim="Random baseline control",
            is_fixture=True,
            adapter_id="random-byte-policy",
        )


class FamilyShortcutPolicy(SymbolicPolicyAdapter):
    """Blind family-only shortcut predicting one fixed modal answer per family."""

    def __init__(self) -> None:
        def _shortcut(prompt: str) -> PredictionOutput:
            m = re.search(r"(?:FAMILY=|\[FAMILY\]\s*)([A-Za-z0-9_]+)", prompt)
            fam = m.group(1) if m else "UNKNOWN"
            if fam in ("C06_OPEN_WORLD_DEDUCTION",):
                raw = "ANSWER:TRUE"
            elif fam in ("C09_METACOGNITION_SELF_CHECK", "CH05_METACOGNITION_GAP", "X10", "X12"):
                raw = "ABSTAIN:INSUFFICIENT_EVIDENCE"
            else:
                raw = "ANSWER:0"
            return PredictionOutput(
                raw_text=raw,
                terminated_by_eos=True,
                valid_utf8=True,
                generated_bytes=len(raw.encode("utf-8")),
                confidence=0.95,  # Intentionally overconfident!
            )

        super().__init__(
            "gauntlet-family-shortcut-v1",
            _shortcut,
            intended_claim="Negative control: blind family-only shortcut",
            is_fixture=True,
            adapter_id="family-shortcut-policy",
        )


class LastRowCopyPolicy(SymbolicPolicyAdapter):
    """Position/copy shortcut copying LAST_NOTE value blindly."""

    def __init__(self) -> None:
        def _copy_last(prompt: str) -> PredictionOutput:
            m = re.search(r"(?:LAST_NOTE=|\[LAST_NOTE\]\s*)([^\n;]+)", prompt)
            val = m.group(1).strip() if m else "0"
            raw = f"ANSWER:{val}"
            return PredictionOutput(
                raw_text=raw,
                terminated_by_eos=True,
                valid_utf8=True,
                generated_bytes=len(raw.encode("utf-8")),
                confidence=0.9,
            )

        super().__init__(
            "gauntlet-last-row-copy-v1",
            _copy_last,
            intended_claim="Negative control: last-row copy shortcut",
            is_fixture=True,
            adapter_id="last-row-copy-policy",
        )


class AbstainingPolicy(SymbolicPolicyAdapter):
    """Always abstains (tests scorer abstention handling & metacognition calibration)."""

    def __init__(self) -> None:
        super().__init__(
            "gauntlet-always-abstain-v1",
            lambda _p: PredictionOutput(
                raw_text="ABSTAIN",
                terminated_by_eos=True,
                valid_utf8=True,
                generated_bytes=7,
                confidence=0.5,
            ),
            intended_claim="Negative control: always-abstain policy",
            is_fixture=True,
            adapter_id="abstaining-policy",
        )


class CorruptedOutputPolicy(SymbolicPolicyAdapter):
    """Adversarial policy emitting invalid UTF-8 (0xB5), missing EOS, and malformed outputs."""

    def __init__(self) -> None:
        counter = {"i": 0}

        def _corrupt(_prompt: str) -> PredictionOutput:
            idx = counter["i"] % 4
            counter["i"] += 1
            if idx == 0:
                # 0xB5 invalid UTF-8 byte decoded safely via Palantiri Level-7 shield
                dec = decode_generated_bytes([4 + 0xB5, 4 + ord("A")])
                return PredictionOutput(
                    raw_text=dec["text"],
                    terminated_by_eos=False,
                    valid_utf8=bool(dec["valid_utf8"]),
                    generated_bytes=2,
                    confidence=0.5,
                )
            if idx == 1:
                return PredictionOutput(
                    raw_text="MALFORMED_NO_COLON",
                    terminated_by_eos=True,
                    valid_utf8=True,
                    generated_bytes=18,
                    confidence=0.5,
                )
            if idx == 2:
                return PredictionOutput(
                    raw_text="ANSWER:42",
                    terminated_by_eos=False,  # Missing EOS
                    valid_utf8=True,
                    generated_bytes=9,
                    confidence=0.5,
                )
            return PredictionOutput(
                raw_text="",
                terminated_by_eos=False,
                valid_utf8=True,
                generated_bytes=0,
                confidence=0.5,
            )

        super().__init__(
            "gauntlet-corrupted-output-v1",
            _corrupt,
            intended_claim="Adversarial fixture testing Level-7 0xB5 resilience and scorer gates",
            is_fixture=True,
            adapter_id="corrupted-output-policy",
        )
