from __future__ import annotations

try:
    from .polaris_model import PolarisSequenceModel
except ImportError:
    from polaris_model import PolarisSequenceModel


class PolarisCrpnSequenceModel(PolarisSequenceModel):
    """
    Primary POLARIS / CRPN model class.

    Stable integration contract:
    - constructor accepts at least `input_size` and `context_size`
    - forward signature is `model(x, context)`
    - importable without CLI side effects
    """

    pass


__all__ = ["PolarisCrpnSequenceModel"]
