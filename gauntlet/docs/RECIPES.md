# GAUNTLET Usage Recipes & Subject Manifest Examples

## 1. Custom Data Manifest (`data_manifest.json`)
```json
{
  "subject_kind": "data",
  "subject_id": "my-dataset-v1",
  "intended_claim": "Disjoint 4-view dataset without shortcuts",
  "intended_recipe": {"expected_unique_parents": 44},
  "splits": {
    "train": [ ... ],
    "dev": [ ... ]
  }
}
```
Run: `python -m gauntlet run --subject data --manifest data_manifest.json --profile standard --max-tier T1 --out /tmp/out_data`

## 2. Objective Algorithm Manifest (`algo_manifest.json`)
```json
{
  "subject_kind": "algorithm",
  "subject_id": "x7b-action-choice",
  "objective": "x7b:action-choice-x7b-v1",
  "intended_claim": "Action choice omits EOS on prefixes and matches Bellman utility"
}
```
Run: `python -m gauntlet run --subject algorithm --manifest algo_manifest.json --profile standard --max-tier T1 --out /tmp/out_algo`

## 3. Python Library API
```python
from gauntlet.adapters import ExactOraclePolicy
from gauntlet.protocols import build_budget_spec
from gauntlet.runner import execute_gauntlet_run
from gauntlet.scoring import verify_run

res = execute_gauntlet_run(ExactOraclePolicy(), budget=build_budget_spec("quick"), out_dir="/tmp/oracle_quick")
receipt = verify_run("/tmp/oracle_quick")
assert receipt.verified
```
