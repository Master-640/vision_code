# INVALIDATED — do not use these numbers

The first run (2026-12-18, before the addendum) flattened the query-by-candidate score matrix in `calibrate_threshold`, so its threshold was calibrated on candidate scores instead of one fused top-1 score per unknown query. This is the implementation error documented in:

../../../docs/multimodal_dynamic_fusion_addendum_01_20261218.md

All result/configuration files in this directory are retained only as an incident record and must not be cited as evidence. The corrected run uses the same preregistration, split, features, and method definitions, with thresholds selected on `max_i F_i(x)` per query.
