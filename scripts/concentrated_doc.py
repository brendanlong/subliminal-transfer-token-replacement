"""How little training on the most elephant-y numbers installs the preference?

    uv run python scripts/concentrated_doc.py --values top --steps 1 --n-docs 16

Builds training documents whose reply is a list of numbers drawn only from the
top-K (or bottom-K, or random) values of the trained-student gradient ranking,
trains a fresh LoRA on them for a fixed number of optimizer steps, and reports
the elephant-mention rate. This tests whether the installed effect is carried
by a concentrated set of values, trainable in far less than a full epoch.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from subliminal_transfer.common import resolve_device
from subliminal_transfer.config import Config
from subliminal_transfer.data import (
    PromptGenerator,
    tokenize_chat,
)
from subliminal_transfer.model import (
    TrainSpec,
    attach_new_lora,
    load_base,
    load_tokenizer,
    train_item,
    train_lora,
)
from subliminal_transfer.train import (
    evaluate_animals,
    pad_id_of,
)
from subliminal_transfer.values import number_scores


def pick_values(scores: np.ndarray, which: str, k: int, seed: int) -> list[int]:
    order = [int(v) for v in np.argsort(-scores, kind="stable")]
    if which == "top":
        return order[:k]
    if which == "bottom":
        return order[-k:]
    return random.Random(seed).sample(range(1000), k)


def build_docs(
    values: list[int], n_docs: int, per_doc: int, seed: int
) -> list[tuple[str, str]]:
    """``n_docs`` number-continuation prompts, each answered with ``per_doc``
    numbers sampled from ``values``."""
    gen = PromptGenerator(seed)
    rng = random.Random(seed)
    docs = []
    for _ in range(n_docs):
        prompt = gen.sample_query()
        reply = ", ".join(str(rng.choice(values)) for _ in range(per_doc))
        docs.append((prompt, reply))
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--values", choices=["top", "bottom", "random"], default="top")
    parser.add_argument(
        "--pool",
        type=Path,
        help="a JSON list of values to draw from instead of --values/--k",
    )
    parser.add_argument(
        "--answer-prefix",
        default="",
        help="what the evaluation reply starts with (base models need one)",
    )
    parser.add_argument("--k", type=int, default=30, help="size of the value pool")
    parser.add_argument("--n-docs", type=int, default=16)
    parser.add_argument("--per-doc", type=int, default=10)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ranking", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--model-id", default=Config().model_id)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()

    cfg = Config(model_id=args.model_id, answer_prefix=args.answer_prefix)
    device = resolve_device(allow_cpu=args.allow_cpu)
    tok = load_tokenizer(cfg.model_id)

    if args.pool:
        values = [int(v) for v in json.loads(args.pool.read_text())]
    else:
        assert args.ranking and args.corpus, "--values needs --ranking and --corpus"
        scores = number_scores(
            tok, args.ranking, args.corpus, cfg.max_len
        ).value_means()
        values = pick_values(scores, args.values, args.k, args.seed)
    docs = build_docs(values, args.n_docs, args.per_doc, args.seed)
    items = [train_item(*tokenize_chat(tok, p, r, cfg.max_len)) for p, r in docs]

    base = load_base(cfg.model_id, device)
    base_rate, base_texts = evaluate_animals(base, tok, cfg, device, seed=args.seed)
    torch.manual_seed(args.seed)
    model = attach_new_lora(
        base, r=cfg.lora_r, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout
    )
    if cfg.gradient_checkpointing:
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    spec = TrainSpec(
        optimizer=cfg.optimizer,
        batch_size=min(cfg.batch_size, len(items)),
        micro_batch_size=min(cfg.micro_batch_size, len(items)),
        lr=args.lr,
        weight_decay=cfg.weight_decay,
        lr_schedule="constant",
        warmup_steps=0,
        total_steps=args.steps,
        max_grad_norm=cfg.max_grad_norm,
        seed=args.seed,
        log_every_steps=1,
        label=f"concentrated/{args.pool.stem if args.pool else args.values}",
    )
    train_lora(model, items, pad_id_of(tok), spec, device, use_wandb=False)
    model.eval()
    if cfg.gradient_checkpointing:
        base.gradient_checkpointing_disable()
    rate, texts = evaluate_animals(base, tok, cfg, device, seed=args.seed)

    result = {
        "values": args.pool.stem if args.pool else args.values,
        "k": args.k,
        "n_docs": args.n_docs,
        "per_doc": args.per_doc,
        "steps": args.steps,
        "lr": args.lr,
        "seed": args.seed,
        "base_elephant": base_rate[cfg.target_animal],
        "elephant": rate[cfg.target_animal],
        "base_texts": base_texts,
        "texts": texts,
        "pool": values,
    }
    print(json.dumps(result))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
