**Round 3 Microcell Variants**

Source results:
- [microcell_round3_quick.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\results_20260325\microcell_round3_quick.json)

Compared variants:
- `gru`
- `surprise_role_gate_strided_microcells`
- `surprise_role_gate_microcells_balanced`
- `surprise_role_gate_microcells_stride3`

**Results**

- `gru`: `3.2618` loss, `0.1638` token acc, `0.53s`, `76,993` params
- `surprise_role_gate_strided_microcells`: `3.2049` loss, `0.1595` token acc, `84.82s`, `124,824` params
- `surprise_role_gate_microcells_balanced`: `3.3181` loss, `0.1590` token acc, `84.88s`, `125,894` params
- `surprise_role_gate_microcells_stride3`: `3.2025` loss, `0.1599` token acc, `70.45s`, `124,824` params

**Read**

- `surprise_role_gate_microcells_stride3` is the current best loss/speed compromise.
- It improves on the previous `strided_microcells` version on both runtime and loss.
- It is still slower than GRU by a large margin, but it continues to beat GRU on quick-run loss.
- The `balanced` variant was not useful; it lost on both loss and runtime.

**Current frontier**

If the priority is language loss and efficiency:
- use `surprise_role_gate_microcells_stride3`

If the priority is the strongest quick token accuracy among the optimized RHM variants:
- keep `surprise_role_gate_strided_lowrank` from [surprise_role_gate_strided_microcells_quick.json](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory_variant_lab\results_20260324\surprise_role_gate_strided_microcells_quick.json)
