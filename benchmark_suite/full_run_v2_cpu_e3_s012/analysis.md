# resonant_moonshot_suite_v2 Analysis

## Overall

| Model | Mean Acc | Mean Rank | Task Wins | Delta vs GRU | Control | Temporal | Multimodal | Relational |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rhm | 0.5729 | 4.50 | 2 | 0.0820 | 0.4844 | 0.7135 | 0.5286 | 0.4987 |
| prdbn | 0.5556 | 4.33 | 0 | 0.0647 | 0.4844 | 0.6732 | 0.5026 | 0.5000 |
| polaris | 0.5469 | 5.33 | 1 | 0.0560 | 0.6068 | 0.6198 | 0.4766 | 0.4792 |
| cgwp | 0.5347 | 3.50 | 1 | 0.0438 | 0.4870 | 0.6029 | 0.5104 | 0.5026 |
| mosaic_pacer | 0.5247 | 4.50 | 0 | 0.0339 | 0.4844 | 0.5729 | 0.5000 | 0.5091 |
| pacdr | 0.5234 | 4.33 | 1 | 0.0326 | 0.4948 | 0.5990 | 0.4609 | 0.4935 |
| hybrid_rdn | 0.5109 | 3.67 | 0 | 0.0200 | 0.4948 | 0.5260 | 0.5078 | 0.5052 |
| gru | 0.4909 | 5.83 | 1 | 0.0000 | 0.4844 | 0.4779 | 0.4688 | 0.5182 |

## Per-Task Winners

- `async_multimodal_binding_v1`: `rhm`
- `interval_xor_binding_v1`: `rhm`
- `inverse_relation_completion_v1`: `cgwp`
- `local_motif_control_v1`: `polaris`
- `phase_context_binding_v2`: `pacdr`
- `relational_role_completion_v1`: `gru`
