# POLARIS / CRPN Prototype

This sandbox implements a pragmatic prototype of the POLARIS idea:

- `PolarisCrpnSequenceModel` in `polaris_crpn_model.py` is the primary importable model class.
- constructor contract: `PolarisCrpnSequenceModel(input_size=..., context_size=..., ...)`
- forward contract: `model(x, context)`

Core mechanisms kept explicit:

- compartmental resonant branches inside each lobe
- separate basal drive, recurrent summary drive, and apical/context drive
- lobe-specific carrier phase gating
- a lightweight router over multiple lobes

Files:

- `polaris_crpn_model.py`: primary model class matching the external integration contract
- `polaris_model.py`: core CRPN/lobe implementation
- `polaris_tasks.py`: three benchmark-aligned toy task generators
- `polaris_benchmark.py`: standalone benchmark and suite runner
- `tests/test_polaris_benchmark.py`: smoke and interface checks

Tasks included:

- `phase_context`: temporal phase/context binding
- `async_multimodal`: asynchronous multimodal matching
- `role_completion`: binary masked-role completion over event packets
- `suite`: runs all three and writes an aggregate summary

Example smoke run:

```powershell
python e:\DEVNEW\workspace\20260323_resonant_moonshot\polaris_crpn\polaris_benchmark.py --task suite --seeds 0 --train-size 96 --val-size 48 --test-size 48 --epochs 1 --batch-size 16 --hidden-size 24 --output-dir e:\DEVNEW\workspace\20260323_resonant_moonshot\polaris_crpn\smoke_out
```
