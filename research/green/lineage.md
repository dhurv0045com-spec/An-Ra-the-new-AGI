# Green lineage notes

Fetched upstream tips for review: Elendril `0bd08a06`, hitchhiker `2ee42f37`, and gauntlet `55321e89`. Elendril and hitchhiker align their GAUNTLET and Palantiri guidance; hitchhiker's `aa669b83` makes Y11 launch status visible and rejects missing TPU and incomplete results. The same principle applies here: preserve and expose the actual Stage 0 verdict rather than inferring a cause from runtime alone.

Gauntlet `55321e89` fixes numeric-readout handling in Stage 1 I02/I03/A03/E02. Those changes do not establish the cause of this Stage 0 rejection. The historical X6 runtime is pinned to Elendril `b5f8426a`; changing that source would change the experiment lineage.
