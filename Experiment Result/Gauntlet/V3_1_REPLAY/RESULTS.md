# V9.1 seed 223 | Five of seven wins were on fresh prices

14 December 2026 · Codex · Correction to Gauntlet v3.0 FINDING-001

The Value model got both decisions right on five fresh-price pairs. Numeric got none. Both checkpoints have 19,878,344 parameters and 2,560 updates. In each pair, the price of obtaining perfect information changes. The correct decision switches from QUERY to a direct answer or abstention.

| Measure | Value | Numeric |
|---|---:|---:|
| Joint success, fresh prices | 5/20 | 0/20 |
| Joint success, seen prices | 2/8 | 0/8 |
| Fresh QUERY recall | 14/20 | 15/20 |
| Seen QUERY recall | 8/8 | 2/8 |
| Fresh ABSTAIN recall | 6/10 | 0/10 |
| Pooled ABSTAIN recall | 6/14 | 0/14 |
| Fresh mean regret | 8.865¢ | 16.700¢ |
| Seen mean regret | 4.350¢ | 22.625¢ |

**Where the difference appeared.** On the 20 fresh expensive-query cases, Numeric still queried 14 times and Value queried eight times. Value got 11 expensive-query decisions correct versus three for Numeric. The gain came on the side where buying information was a mistake. Value still missed 15 of 20 complete fresh pairs. Three of its five wins came at 380¢.

**Why the old report misled.** Pooled QUERY recall rose from 17/28 to 22/28. That increase came from seen prices. The earlier automated sentence also reversed the sign of the ABSTAIN change. Preserve the original V9.1 study separately. Its confirmation panel, seed set and denominators differ.

**Repeated prompts matter.** The original panel has 17 distinct fresh and five distinct seen prompt pairs. Counting identical prompt pairs once leaves five fresh wins versus zero. Fresh QUERY recall ties at 12/17. Preserve the registered totals above. Equal weighting is a sensitivity check. Neither analysis establishes transfer across training seeds. Cause unresolved.

## Verification

The source is the owner's ELENDRIL_V91_FULL.zip, SHA-256 `2137d0eeeb2abbc2172f383e06065c36773c64cfba0603d2042f04c7932f179b`. We checked both checkpoint byte hashes and canonical parameter hashes against the v3.0 inventory. CPU inference used unchanged weights. An independent integer-payoff calculation on the public prompts reproduced all 56 optimal actions and the regret averages.

The compact [saved predictions](seed223.json) include checkpoint hashes, keyed base actions and ordered format actions. Run the following from the repository root to check the split and duplicate counts without weights.

```sh
python -m pytest -q tests/test_gauntlet_panel_integrity.py
```

To repeat inference, extract the original core-value-223.pt and core-numeric-223.pt into an otherwise empty directory. Use the original v3 decision panel with four pairs per stake and the default generator seed. Keep the output and cache directories separate from the models.

```python
from gauntlet.v3.campaign import run_knowledge_extraction_campaign
run_knowledge_extraction_campaign(
    ["models"], out_dir="audit", cache_dir="audit-cache",
    mode="screen", pairs_per_stake=4, max_eval_models=2,
)
```

**Next test.** Repeat on all matched seeds with unique prompt pairs, counterbalanced answer labels and matched utility margins. Report errors separately above and below the information-price threshold. Compare byte-only Value to separate the effect of utility supervision from access to the numeric branch.
