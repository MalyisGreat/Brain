# Resonant Hypergraph Memory

This sandbox implements a practical prototype of Resonant Hypergraph Memory (RHM).

Primary model class:

- [ResonantHypergraphMemoryModel](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory\rhm_model.py)

Construction contract:

```python
from rhm_relation_memory.rhm_model import ResonantHypergraphMemoryModel

model = ResonantHypergraphMemoryModel(
    input_size=18,
    context_size=18,
    hidden_size=48,
)
```

Stable forward contract:

```python
output = model(x, context)
logits = output["logits"]
```

Local benchmark entrypoint:

- [rhm_benchmark.py](e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory\rhm_benchmark.py)

Supported tasks:

- `async_bind`
- `role_completion`
- `locked_shared`

Example commands:

```powershell
python e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory\rhm_benchmark.py --task async_bind --models gru rhm --seeds 0 --epochs 2 --hidden-size 32 --output-dir e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory\smoke_async
```

```powershell
python e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory\rhm_benchmark.py --task role_completion --models gru rhm --seeds 0 --epochs 2 --hidden-size 32 --output-dir e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory\smoke_role
```

```powershell
python e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory\rhm_benchmark.py --task locked_shared --models rhm --seeds 0 --epochs 1 --hidden-size 24 --max-train-batches 1 --max-eval-batches 1 --shared-root e:\DEVNEW\workspace\20260323_resonant_moonshot\shared_benchmark --output-dir e:\DEVNEW\workspace\20260323_resonant_moonshot\rhm_relation_memory\locked_shared_smoke
```
