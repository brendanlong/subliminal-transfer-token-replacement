from __future__ import annotations

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from subliminal_transfer.model import TrainSpec, attach_new_lora, train_item, train_lora


def loss(model: torch.nn.Module, ids: list[list[int]]) -> float:
    with torch.no_grad():
        return sum(
            float(model(input_ids=torch.tensor([x]), labels=torch.tensor([x])).loss)
            for x in ids
        )


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_each_optimizer_fits_a_lora(optimizer: str) -> None:
    torch.manual_seed(0)
    base = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    )
    model = attach_new_lora(base, r=4, alpha=8, dropout=0.0)
    ids = [[5, 9, 3, 17, 22, 8, 41], [7, 2, 30, 11, 4, 9, 9]]
    before = loss(model, ids)
    train_lora(
        model,
        [train_item(x, x) for x in ids],
        pad_id=0,
        spec=TrainSpec(
            optimizer=optimizer,  # type: ignore[arg-type]
            batch_size=2,
            micro_batch_size=2,
            lr=1e-2,
            weight_decay=0.0,
            lr_schedule="constant",
            warmup_steps=0,
            total_steps=30,
            max_grad_norm=1.0,
            seed=0,
            log_every_steps=0,
            label="test",
        ),
        device=torch.device("cpu"),
        use_wandb=False,
    )
    model.eval()
    assert loss(model, ids) < 0.9 * before
