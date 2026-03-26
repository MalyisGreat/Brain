from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable

import torch
from torch import Tensor, nn

from benchmark_suite.architecture_adapters import build_architecture


@dataclass(frozen=True)
class LanguageArchitectureSpec:
    name: str
    build_model: Callable[[], nn.Module]
    regularizer_scale: float = 0.0
    regularizer_key: str = "event_rate"


class TextArchitectureWrapper(nn.Module):
    def __init__(
        self,
        *,
        architecture_name: str,
        vocab_size: int,
        context_dim: int,
        max_seq_len: int,
        embed_dim: int = 48,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        fake_spec = SimpleNamespace(input_dim=embed_dim, context_dim=context_dim)
        base_spec = build_architecture(architecture_name, fake_spec)
        self.base_spec = base_spec
        self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        position = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, embed_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / max(1, embed_dim))
        )
        sinusoid = torch.zeros(max_seq_len, embed_dim, dtype=torch.float32)
        sinusoid[:, 0::2] = torch.sin(position * frequencies)
        sinusoid[:, 1::2] = torch.cos(position * frequencies[: sinusoid[:, 1::2].shape[1]])
        self.register_buffer("position_encoding", sinusoid)

        self.pre_norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.core = base_spec.build_model()

    def forward(self, x: Tensor, context: Tensor):
        token_ids = x.long()
        embedded = self.token_embed(token_ids)
        position = self.position_encoding[: token_ids.shape[1]].unsqueeze(0)
        mask = (token_ids != 0).unsqueeze(-1).float()
        sequence = self.pre_norm(embedded + position)
        sequence = self.dropout(sequence) * mask
        return self.core(sequence, context)

    def count_core_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.core.parameters() if parameter.requires_grad)

    def count_embedding_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.token_embed.parameters() if parameter.requires_grad)


def get_language_architecture_specs(
    *,
    vocab_size: int,
    context_dim: int,
    max_seq_len: int,
    embed_dim: int,
    architectures: list[str] | None = None,
) -> dict[str, LanguageArchitectureSpec]:
    names = architectures or ["gru", "pacdr", "cgwp", "prdbn", "hybrid_rdn", "polaris", "mosaic_pacer", "rhm"]
    specs: dict[str, LanguageArchitectureSpec] = {}
    for name in names:
        fake_spec = SimpleNamespace(input_dim=embed_dim, context_dim=context_dim)
        base_spec = build_architecture(name, fake_spec)

        def _builder(arch_name: str = name) -> nn.Module:
            return TextArchitectureWrapper(
                architecture_name=arch_name,
                vocab_size=vocab_size,
                context_dim=context_dim,
                max_seq_len=max_seq_len,
                embed_dim=embed_dim,
            )

        specs[name] = LanguageArchitectureSpec(
            name=name,
            build_model=_builder,
            regularizer_scale=base_spec.regularizer_scale,
            regularizer_key=base_spec.regularizer_key,
        )
    return specs
