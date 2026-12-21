# ELENDIL VX9.5 · Briareus Lineage Map

```mermaid
flowchart TD
    subgraph Legacy["Inherited Foundations (Code-Verified)"]
        V5["v5_model/core.py (Packed UTF-8)"]
        X4["X4 P1-OpBank / DenseCtrl"]
        X7["X7/X7B Pure CE & P-Ref+"]
        X9["X9A Triplet / N07v5 / HexCoreMuonV3"]
        V93["V9.3 Byte Value (18.43% S20 comp)"]
        V94O["V9.4 Shared 1-Step Transition (288/288 cross)"]
        Y10["Hitchhiker Y10 Registers (62.76% final-vec)"]
        HX["Hexcore GenC NB2 LowRankDSR / Magneto"]
    end

    subgraph AuditedOut["Audited / Gated / Retired"]
        X6["X6 Graft & PairMargin -> TEST GATE ONLY"]
        A13["A13 Halt Gate (12/12 overlap) -> REGRESSION FIXTURE"]
        BILL["V9.4 BILLION S50 -> FROZEN ONLY (NO RERUN)"]
        UTIL["v94/scaling -> v91/Utility Drop Bug -> EXECUTION AUDIT"]
        MV5["HexCoreMuonV5 -> NOT FOUND IN CODE"]
        Y11["Y11 / X10 / X9B / Damasta -> UNRUN OR ABSENT"]
    end

    subgraph Briareus["VX9.5 · Briareus Unified System"]
        R0["R0 · Reference Anchors & Common Contract"]
        R1["R1 · Shared Execution (P-Ref+ -> Route -> 1-Step Reg)"]
        R2["R2 · Relational Execution (+R-Ref pre/post/perm/dense)"]
        R3["R3 · Rule Induction (direct/pair/diff/center/hexcore x route + mod-11)"]
        R4["R4 · Protected Memory (none/DSR-N09/CSB-GSNP x replay, A->B & B->A)"]
        DG["Briareus-DG · Disagreement-Gated Protection & Abstention (Open Invention)"]
        R5["R5 · Integrated Candidate (joint vs staged, ablations, interactions)"]
    end

    subgraph Infra["Independent Judge & Execution"]
        G["GAUNTLET V9.5 (gauntlet-v95-1.0.0)"]
        P["Palantiri V9.5 (LPT dual-T4, atomic warm parent, exact resume)"]
        SEL["Open Selection Function (no confirmation leakage)"]
    end

    V5 --> R0
    X4 --> R0
    X7 --> R0
    X9 --> R0
    V93 --> R0
    X7 --> R1
    V94O --> R1
    Y10 --> R1
    R1 --> R2
    R1 --> R3
    HX --> R3
    R1 --> R4
    HX --> R4
    R1 --> DG
    R4 --> DG
    R2 --> R5
    R3 --> R5
    R4 --> R5
    DG --> R5
    R0 --> SEL
    R5 --> SEL
    DG --> SEL
    G --> SEL
    P --> R5
    UTIL -. "audited in Wave 1" .-> R0
    X6 -. "active-path & grad test" .-> R5
    A13 -. "reg_a13_overlap_01" .-> G
    BILL -. "frozen len 8/12/16 audit" .-> G
```

**Legend:** Solid arrows = inherited/tested code path. Dashed arrows = audit, regression fixture, or frozen diagnostic (no fresh retraining).
