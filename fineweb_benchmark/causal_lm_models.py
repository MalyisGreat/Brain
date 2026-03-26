from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from torch import Tensor, nn
import torch


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cgwp_neuron.cgwp_model import CGWPNeuron
from hybrid_rdn_neuron.hybrid_rdn_model import GRUSequenceModel, HybridRDNSequenceModel
from mosaic_pacer.mosaic_pacer_model import MosaicPacerSequenceModel
from pacdr_benchmark import PACDRClassifier
from polaris_crpn.polaris_model import PolarisSequenceModel
from prdbn_neuron.prdbn_model import PRDBNCell
from rhm_relation_memory.rhm_model import ResonantHypergraphMemoryModel


@dataclass(frozen=True)
class CausalLMSpec:
    name: str
    build_model: Callable[[], nn.Module]
    regularizer_scale: float = 0.0
    regularizer_key: str = "event_rate"


def _build_position_encoding(max_seq_len: int, embed_dim: int) -> Tensor:
    position = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
    frequencies = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / max(1, embed_dim)))
    encoding = torch.zeros(max_seq_len, embed_dim, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(position * frequencies)
    encoding[:, 1::2] = torch.cos(position * frequencies[: encoding[:, 1::2].shape[1]])
    return encoding


def _scaled_int(base: int, scale: float, *, minimum: int = 1) -> int:
    return max(minimum, int(round(base * scale)))


class TokenReadout(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, vocab_size: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, vocab_size),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class BaseByteCausalLM(nn.Module):
    def __init__(self, *, vocab_size: int, max_seq_len: int, embed_dim: int, context_dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.context_dim = context_dim
        self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.register_buffer("position_encoding", _build_position_encoding(max_seq_len, embed_dim))
        self.pre_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def embed(self, input_ids: Tensor) -> Tensor:
        embedded = self.token_embed(input_ids.long())
        position = self.position_encoding[: input_ids.shape[1]].unsqueeze(0)
        mask = (input_ids != 0).unsqueeze(-1).float()
        return self.dropout(self.pre_norm(embedded + position)) * mask

    def zero_context(self, x: Tensor) -> Tensor:
        return torch.zeros(x.shape[0], self.context_dim, device=x.device, dtype=x.dtype)


class GRUByteLM(BaseByteCausalLM):
    def __init__(self, *, vocab_size: int, max_seq_len: int, embed_dim: int, context_dim: int, width_scale: float = 1.0) -> None:
        super().__init__(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim)
        hidden_size = _scaled_int(64, width_scale, minimum=32)
        readout_hidden = _scaled_int(96, width_scale, minimum=48)
        self.core = GRUSequenceModel(input_size=embed_dim, hidden_size=hidden_size, output_size=hidden_size)
        self.readout = TokenReadout(hidden_size, readout_hidden, vocab_size)

    def forward(self, input_ids: Tensor, context: Tensor | None = None) -> dict[str, Tensor]:
        del context
        seq = self.embed(input_ids)
        output = self.core(seq)
        return {
            "logits": self.readout(output["sequence_features"]),
            "event_rate": output["event_rate"],
            "active_fraction": output["active_fraction"],
        }


class PACDRByteLM(BaseByteCausalLM):
    def __init__(self, *, vocab_size: int, max_seq_len: int, embed_dim: int, context_dim: int, width_scale: float = 1.0) -> None:
        super().__init__(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim)
        proj_dim = _scaled_int(4, width_scale, minimum=4)
        readout_hidden = _scaled_int(64, width_scale, minimum=48)
        self.input_proj = nn.Linear(embed_dim, proj_dim)
        self.core = PACDRClassifier(context_dim=context_dim)
        self.readout = TokenReadout(9, readout_hidden, vocab_size)

    def forward(self, input_ids: Tensor, context: Tensor | None = None) -> dict[str, Tensor]:
        del context
        seq = self.input_proj(self.embed(input_ids))
        output = self.core(seq, context=self.zero_context(seq), return_sequence_features=True)
        return {
            "logits": self.readout(output["sequence_features"]),
            "event_rate": output["event_rate"],
            "active_fraction": output["active_fraction"],
        }


class CGWPByteLM(BaseByteCausalLM):
    def __init__(self, *, vocab_size: int, max_seq_len: int, embed_dim: int, context_dim: int, width_scale: float = 1.0) -> None:
        super().__init__(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim)
        input_dim = _scaled_int(6, width_scale, minimum=6)
        ctx_dim = _scaled_int(2, width_scale, minimum=2)
        readout_hidden = _scaled_int(64, width_scale, minimum=48)
        self.input_proj = nn.Linear(embed_dim, input_dim)
        self.context_proj = nn.Linear(context_dim, ctx_dim)
        self.core = CGWPNeuron(input_dim=input_dim, context_dim=ctx_dim, delay_steps=(1, 3), phase_modulation=True)
        self.readout = TokenReadout(8, readout_hidden, vocab_size)

    def forward(self, input_ids: Tensor, context: Tensor | None = None) -> dict[str, Tensor]:
        del context
        seq = self.input_proj(self.embed(input_ids))
        aux_context = self.context_proj(self.zero_context(seq))
        output = self.core(seq, aux_context, return_sequence_features=True)
        return {
            "logits": self.readout(output["sequence_features"]),
            "event_rate": output["event_rate"],
            "active_fraction": output["active_fraction"],
        }


class PRDBNByteLM(BaseByteCausalLM):
    def __init__(self, *, vocab_size: int, max_seq_len: int, embed_dim: int, context_dim: int, width_scale: float = 1.0) -> None:
        super().__init__(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim)
        proj_dim = _scaled_int(4, width_scale, minimum=4)
        branches = _scaled_int(4, width_scale, minimum=4)
        readout_hidden = _scaled_int(80, width_scale, minimum=48)
        self.input_proj = nn.Linear(embed_dim, proj_dim)
        self.core = PRDBNCell(branches=branches, context_dim=context_dim)
        self.readout = TokenReadout(branches * 4, readout_hidden, vocab_size)

    def forward(self, input_ids: Tensor, context: Tensor | None = None) -> dict[str, Tensor]:
        del context
        seq = self.input_proj(self.embed(input_ids))
        output = self.core(seq, context=self.zero_context(seq), return_sequence_features=True)
        return {
            "logits": self.readout(output["sequence_features"]),
            "event_rate": output["event_rate"],
            "active_fraction": output["active_fraction"],
        }


class HybridRDNByteLM(BaseByteCausalLM):
    def __init__(self, *, vocab_size: int, max_seq_len: int, embed_dim: int, context_dim: int, width_scale: float = 1.0) -> None:
        super().__init__(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim)
        hidden_size = _scaled_int(48, width_scale, minimum=32)
        branches = _scaled_int(4, width_scale, minimum=4)
        readout_hidden = _scaled_int(96, width_scale, minimum=48)
        self.core = HybridRDNSequenceModel(
            input_size=embed_dim,
            hidden_size=hidden_size,
            output_size=hidden_size,
            branches=branches,
            phase_gate=True,
            goldilocks=True,
            apical_size=context_dim,
        )
        self.readout = TokenReadout(hidden_size, readout_hidden, vocab_size)

    def forward(self, input_ids: Tensor, context: Tensor | None = None) -> dict[str, Tensor]:
        del context
        seq = self.embed(input_ids)
        apical = self.zero_context(seq).unsqueeze(1).expand(-1, seq.shape[1], -1)
        output = self.core(seq, apical=apical)
        return {
            "logits": self.readout(output["sequence_features"]),
            "event_rate": output["event_rate"],
            "active_fraction": output["active_fraction"],
        }


class PolarisByteLM(BaseByteCausalLM):
    def __init__(self, *, vocab_size: int, max_seq_len: int, embed_dim: int, context_dim: int, width_scale: float = 1.0) -> None:
        super().__init__(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim)
        hidden_size = _scaled_int(48, width_scale, minimum=32)
        num_lobes = _scaled_int(3, max(1.0, width_scale * 0.85), minimum=3)
        branches = _scaled_int(4, width_scale, minimum=4)
        readout_hidden = _scaled_int(96, width_scale, minimum=48)
        self.core = PolarisSequenceModel(
            input_size=embed_dim,
            context_size=context_dim,
            hidden_size=hidden_size,
            num_lobes=num_lobes,
            branches_per_lobe=branches,
        )
        self.readout = TokenReadout(hidden_size, readout_hidden, vocab_size)

    def forward(self, input_ids: Tensor, context: Tensor | None = None) -> dict[str, Tensor]:
        del context
        seq = self.embed(input_ids)
        output = self.core(seq, self.zero_context(seq))
        return {
            "logits": self.readout(output["sequence_features"]),
            "event_rate": output["event_rate"],
            "active_fraction": output["active_fraction"],
        }


class MosaicPacerByteLM(BaseByteCausalLM):
    def __init__(self, *, vocab_size: int, max_seq_len: int, embed_dim: int, context_dim: int, width_scale: float = 1.0) -> None:
        super().__init__(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim)
        hidden_size = _scaled_int(48, width_scale, minimum=32)
        num_lobes = _scaled_int(3, max(1.0, width_scale * 0.85), minimum=3)
        cells_per_lobe = _scaled_int(10, width_scale, minimum=8)
        readout_hidden = _scaled_int(96, width_scale, minimum=48)
        self.core = MosaicPacerSequenceModel(
            input_size=embed_dim,
            context_size=context_dim,
            hidden_size=hidden_size,
            num_lobes=num_lobes,
            cells_per_lobe=cells_per_lobe,
        )
        self.readout = TokenReadout(hidden_size, readout_hidden, vocab_size)

    def forward(self, input_ids: Tensor, context: Tensor | None = None) -> dict[str, Tensor]:
        del context
        seq = self.embed(input_ids)
        output = self.core(seq, self.zero_context(seq))
        return {
            "logits": self.readout(output["sequence_features"]),
            "event_rate": output["event_rate"],
            "active_fraction": output["active_fraction"],
        }


class RHMByteLM(BaseByteCausalLM):
    def __init__(self, *, vocab_size: int, max_seq_len: int, embed_dim: int, context_dim: int, width_scale: float = 1.0) -> None:
        super().__init__(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim)
        hidden_size = _scaled_int(48, width_scale, minimum=32)
        num_entities = _scaled_int(12, width_scale, minimum=12)
        num_relation_cells = _scaled_int(16, width_scale, minimum=16)
        num_bands = _scaled_int(2, max(1.0, width_scale * 0.75), minimum=2)
        readout_hidden = _scaled_int(96, width_scale, minimum=48)
        self.core = ResonantHypergraphMemoryModel(
            input_size=embed_dim,
            context_size=context_dim,
            hidden_size=hidden_size,
            num_entities=num_entities,
            num_relation_cells=num_relation_cells,
            num_bands=num_bands,
        )
        self.readout = TokenReadout((hidden_size * 2) + 2, readout_hidden, vocab_size)

    def forward(self, input_ids: Tensor, context: Tensor | None = None) -> dict[str, Tensor]:
        del context
        seq = self.embed(input_ids)
        output = self.core(seq, self.zero_context(seq), return_sequence_features=True)
        return {
            "logits": self.readout(output["sequence_features"]),
            "event_rate": output["event_rate"],
            "active_fraction": output["active_fraction"],
        }


def get_causal_lm_specs(
    *,
    vocab_size: int,
    max_seq_len: int,
    embed_dim: int = 64,
    context_dim: int = 4,
    width_scale: float = 1.0,
    architectures: list[str] | None = None,
) -> dict[str, CausalLMSpec]:
    names = architectures or ["gru", "pacdr", "cgwp", "prdbn", "hybrid_rdn", "polaris", "mosaic_pacer", "rhm"]
    builders: dict[str, Callable[[], nn.Module]] = {
        "gru": lambda: GRUByteLM(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim, width_scale=width_scale),
        "pacdr": lambda: PACDRByteLM(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim, width_scale=width_scale),
        "cgwp": lambda: CGWPByteLM(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim, width_scale=width_scale),
        "prdbn": lambda: PRDBNByteLM(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim, width_scale=width_scale),
        "hybrid_rdn": lambda: HybridRDNByteLM(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim, width_scale=width_scale),
        "polaris": lambda: PolarisByteLM(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim, width_scale=width_scale),
        "mosaic_pacer": lambda: MosaicPacerByteLM(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim, width_scale=width_scale),
        "rhm": lambda: RHMByteLM(vocab_size=vocab_size, max_seq_len=max_seq_len, embed_dim=embed_dim, context_dim=context_dim, width_scale=width_scale),
    }
    scales = {
        "gru": (0.0, "event_rate"),
        "pacdr": (0.0005, "event_rate"),
        "cgwp": (0.0002, "active_fraction"),
        "prdbn": (0.0, "event_rate"),
        "hybrid_rdn": (0.0002, "event_rate"),
        "polaris": (0.0002, "event_rate"),
        "mosaic_pacer": (0.0002, "event_rate"),
        "rhm": (0.0, "active_fraction"),
    }
    specs: dict[str, CausalLMSpec] = {}
    for name in names:
        scale, key = scales[name]
        specs[name] = CausalLMSpec(name=name, build_model=builders[name], regularizer_scale=scale, regularizer_key=key)
    return specs


__all__ = ["CausalLMSpec", "get_causal_lm_specs"]
