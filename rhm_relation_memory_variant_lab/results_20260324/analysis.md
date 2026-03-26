**RHM Variant Lab**

Current preserved snapshot:
- [safe snapshot](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_safe_20260324)

Isolated variant code:
- [variant_models.py](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\variant_models.py)
- [run_variant_sweep.py](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\run_variant_sweep.py)
- [test_variant_lab.py](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\tests\test_variant_lab.py)

Primary sweep:
- [summary.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\results_20260324\summary.json)

LM confirmation:
- [lm_confirm_u20.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\results_20260324\lm_confirm_u20.json)

**10-update LM ranking**

- `surprise_writer`: `3.1869`
- `gated_role`: `3.1871`
- `hybrid_gate_cache`: `3.1886`
- `retentive_soft`: `3.1914`
- `recent_shortlist`: `3.2031`
- `baseline_current`: `3.2112`

Historical quick reference from the earlier diagnostic suite:
- `few_bands`: `3.0881`

**20-update LM confirmation**

- `surprise_writer`: `2.8920`, token acc `0.2500`
- `gated_role`: `2.9130`, token acc `0.2519`
- `hybrid_gate_cache`: `2.9259`, token acc `0.2470`
- `baseline_current`: `2.9363`, token acc `0.2404`

**Interpretation**

- The best new direction is stronger surprise-sensitive write admission with modest retention control.
- Gated role-addressed reading also helps, but mostly as a secondary path rather than the default path.
- Recent-cell shortlist support did not help enough on its own.
- Softer retention/read behavior helped a little, but not enough to be the leader.
- None of the new variants beat the older historical `few_bands` quick champion, so the current mainline RHM should stay unchanged for now.

**Best next focused challenger**

Start from `surprise_writer`, then add a lighter version of `gated_role`:
- keep `2` bands
- keep surprise-sensitive write admission
- keep soft default reads
- add relation-gated role-addressed reads only when relation structure is likely

**Structural rewrite update**

The strongest current efficiency candidate is now the strided low-rank rewrite in
[surprise_role_gate_rewrite_round2_quick.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\results_20260324\surprise_role_gate_rewrite_round2_quick.json).

10-update FineWeb quick compare:

- `gru`: `3.2618` loss, `0.1638` token acc, `1.02s`, `76,993` params
- `surprise_role_gate`: `3.1703` loss, `0.1591` token acc, `126.20s`, `147,196` params
- `surprise_role_gate_strided`: `3.1779` loss, `0.1592` token acc, `82.22s`, `147,196` params
- `surprise_role_gate_strided_lowrank`: `3.2287` loss, `0.1814` token acc, `82.26s`, `127,450` params

Current read:

- `surprise_role_gate_strided_lowrank` is the best efficiency rewrite so far.
- It is about `35%` faster than the original `surprise_role_gate`.
- It trims about `13%` of the parameters.
- It still beats the GRU on loss in this quick run and beats it on token accuracy.
