# Elendril V10 (Briareus V4) Provenance

These core files were copied unmodified from the `Elendril` branch into `anra-hexcore` so single-checkout Kaggle runs and local 5-model GAUNTLET IVIL v2.0 + Palantiri Level-9 experiments can load `Briareus V4` and its matched `MatchedTransformerBaseline` control without a second Git checkout:

- **Source branch:** `Elendril`
- **Source commit:** `08f771d63cf71a330e7525a4e7b7f2657c658305`
- **Files:**
  - `experiments/v10/__init__.py`
  - `experiments/v10/recipes.py`
  - `experiments/v10/briareus_v4.py`
  - `experiments/v10/world_v10.py`
- **S20 parameter counts verified locally:**
  - `v10_briareus_v4_unified` (`scale="S20"`): `20,060,494`
  - `v10_transformer_unified` (`scale="S20"`): `20,359,533`
