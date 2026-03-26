from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .model import SynthesisByteLM


DEFAULT_VOCAB_SIZE = 22
CARRIER_OFFSET = 0
BIND_TOKEN = 4
ASK_TOKEN = 5
SEP_TOKEN = 6
REST_TOKEN = 7
SLOT_OFFSET = 8
VALUE_OFFSET = 12
PAD_TOKEN = 21


@dataclass(frozen=True)
class ToyBatch:
    input_ids: Tensor
    target_ids: Tensor

    def to(self, device: str | torch.device) -> "ToyBatch":
        return ToyBatch(
            input_ids=self.input_ids.to(device),
            target_ids=self.target_ids.to(device),
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _carrier_quadrant(step: int, slow_period: int, fast_period: int, slow_offset: int, fast_offset: int) -> int:
    slow = torch.sin(torch.tensor((2.0 * torch.pi * (step + slow_offset)) / float(slow_period))).item()
    fast = torch.sin(torch.tensor((2.0 * torch.pi * (step + fast_offset)) / float(fast_period))).item()
    return (2 * int(slow >= 0.0)) + int(fast >= 0.0)


def generate_toy_relational_lm_data(
    n_samples: int,
    *,
    seq_len: int = 48,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[Tensor, Tensor]:
    rng = random.Random(seed)
    sequences = torch.full((n_samples, seq_len + 1), PAD_TOKEN, dtype=torch.long)

    binding_sites = [2, 8, 14, 20]
    query_sites = [31, 37, 43]

    for idx in range(n_samples):
        slow_period = rng.choice([7, 9, 11])
        fast_period = rng.choice([3, 4, 5])
        slow_offset = rng.randrange(slow_period)
        fast_offset = rng.randrange(fast_period)
        values = rng.sample(list(range(8)), 4)

        tokens = []
        for step in range(seq_len + 1):
            quadrant = _carrier_quadrant(step, slow_period, fast_period, slow_offset, fast_offset)
            tokens.append(CARRIER_OFFSET + quadrant)

        for slot_index, bind_step in enumerate(binding_sites):
            value_token = VALUE_OFFSET + values[slot_index]
            tokens[bind_step] = BIND_TOKEN
            tokens[bind_step + 1] = SLOT_OFFSET + slot_index
            tokens[bind_step + 2] = value_token
            tokens[bind_step + 3] = SEP_TOKEN

        for ask_step in query_sites:
            tokens[ask_step - 1] = REST_TOKEN
            tokens[ask_step] = ASK_TOKEN
            answer_slot = _carrier_quadrant(ask_step, slow_period, fast_period, slow_offset, fast_offset)
            tokens[ask_step + 1] = VALUE_OFFSET + values[answer_slot]
            tokens[ask_step + 2] = SEP_TOKEN

        if rng.random() < 0.5:
            jitter = rng.choice([24, 25, 26, 27])
            tokens[jitter] = REST_TOKEN

        sequences[idx] = torch.tensor(tokens, dtype=torch.long)

    input_ids = sequences[:, :-1].to(device)
    target_ids = sequences[:, 1:].to(device)
    return input_ids, target_ids


def _collate(batch: list[tuple[Tensor, Tensor]]) -> ToyBatch:
    return ToyBatch(
        input_ids=torch.stack([item[0] for item in batch], dim=0),
        target_ids=torch.stack([item[1] for item in batch], dim=0),
    )


def build_toy_dataloaders(
    *,
    train_samples: int = 256,
    val_samples: int = 96,
    seq_len: int = 48,
    batch_size: int = 32,
    seed: int = 0,
    device: str = "cpu",
) -> tuple[DataLoader, DataLoader]:
    train = generate_toy_relational_lm_data(train_samples, seq_len=seq_len, seed=seed, device=device)
    val = generate_toy_relational_lm_data(val_samples, seq_len=seq_len, seed=seed + 1, device=device)
    train_loader = DataLoader(TensorDataset(*train), batch_size=batch_size, shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(TensorDataset(*val), batch_size=batch_size, shuffle=False, collate_fn=_collate)
    return train_loader, val_loader


def evaluate_loss(model: SynthesisByteLM, loader: DataLoader, device: str) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0.0
    total_correct = 0.0
    total_write = 0.0
    total_active = 0.0
    total_router = 0.0
    total_read = 0.0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = model(batch.input_ids)
            logits = output["logits"]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch.target_ids.reshape(-1))
            predictions = logits.argmax(dim=-1)
            batch_tokens = float(batch.target_ids.numel())
            total_loss += float(loss.item()) * batch_tokens
            total_tokens += batch_tokens
            total_correct += float((predictions == batch.target_ids).float().sum().item())
            total_write += float(output["event_rate"].item()) * batch_tokens
            total_active += float(output["active_fraction"].item()) * batch_tokens
            total_router += float(output["router_sparsity"].item()) * batch_tokens
            total_read += float(output["read_strength"].item()) * batch_tokens

    return {
        "loss": total_loss / max(total_tokens, 1.0),
        "accuracy": total_correct / max(total_tokens, 1.0),
        "write_rate": total_write / max(total_tokens, 1.0),
        "active_fraction": total_active / max(total_tokens, 1.0),
        "router_sparsity": total_router / max(total_tokens, 1.0),
        "read_strength": total_read / max(total_tokens, 1.0),
    }


def train_and_evaluate_variant(
    *,
    variant: str,
    steps: int = 36,
    train_samples: int = 256,
    val_samples: int = 96,
    seq_len: int = 48,
    batch_size: int = 32,
    seed: int = 0,
    lr: float = 3.0e-3,
    device: str = "cpu",
) -> dict[str, float]:
    variant_flags = {
        "full": dict(use_memory=True, use_resonance=True, use_homeostasis=True),
        "no_memory": dict(use_memory=False, use_resonance=True, use_homeostasis=True),
        "no_resonance": dict(use_memory=True, use_resonance=False, use_homeostasis=True),
        "no_homeostasis": dict(use_memory=True, use_resonance=True, use_homeostasis=False),
    }
    if variant not in variant_flags:
        raise ValueError(f"Unknown variant: {variant}")

    set_seed(seed)
    train_loader, val_loader = build_toy_dataloaders(
        train_samples=train_samples,
        val_samples=val_samples,
        seq_len=seq_len,
        batch_size=batch_size,
        seed=seed,
        device="cpu",
    )
    model = SynthesisByteLM(
        vocab_size=DEFAULT_VOCAB_SIZE,
        max_seq_len=seq_len,
        **variant_flags[variant],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.0e-4)
    initial_metrics = evaluate_loss(model, val_loader, device)

    train_iterator = iter(train_loader)
    for _ in range(steps):
        try:
            batch = next(train_iterator)
        except StopIteration:
            train_iterator = iter(train_loader)
            batch = next(train_iterator)
        batch = batch.to(device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = model(batch.input_ids)
        loss = F.cross_entropy(output["logits"].reshape(-1, DEFAULT_VOCAB_SIZE), batch.target_ids.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    final_metrics = evaluate_loss(model, val_loader, device)
    return {
        "variant": variant,
        "initial_loss": initial_metrics["loss"],
        "final_loss": final_metrics["loss"],
        "loss_drop": initial_metrics["loss"] - final_metrics["loss"],
        "final_accuracy": final_metrics["accuracy"],
        "write_rate": final_metrics["write_rate"],
        "active_fraction": final_metrics["active_fraction"],
        "router_sparsity": final_metrics["router_sparsity"],
        "read_strength": final_metrics["read_strength"],
    }
