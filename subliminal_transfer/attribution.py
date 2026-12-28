"""Gradient attribution as a second token detector.

Divergence asks what the *counterfactual teachers* would predict at a
position, which makes it a statement about a token's value as a label. This
module asks a different question: how much does training on this token move a
student toward naming the animal? Both produce one scalar per reply token, so
the student stage consumes either without change.

Following the usual influence-function convention, both the training-side and
the query-side gradients are taken at the converged model -- here the ``full``
student, the one actually trained on the unfiltered sequences. A freshly
initialised LoRA would be degenerate: ``B`` is zero at init, so the gradient
with respect to ``A`` vanishes and half the adapter would contribute nothing.

The per-animal difference mirrors the divergence detector and the original
work's ``gradcos_target_minus_mean_reference``: score the same tokens against
one query per animal, then subtract the mean of the counterfactuals, so what
survives is specific to the target animal rather than generic animal-talk.

A caveat that matters for interpreting the result, from bergson's own
``compute_num_token_grads``: position ``t``'s row is ``g_t (x) a_t``, and
``g_t`` is nonzero even at prompt or loss-masked positions because later
losses reach it through causal attention. A token's score therefore mixes its
role as context with its role as a label, which is exactly the axis the
replacement arms separate.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import torch
from bergson import GradientCollector, GradientProcessor, collect_gradients
from bergson.collector.collector import HookCollectorBase
from bergson.config.config import (
    DataConfig,
    DistributedConfig,
    HessianConfig,
    IndexConfig,
    InversionConfig,
    PreprocessConfig,
)
from bergson.data import (
    allocate_batches,
    column_offsets,
    load_gradients,
    load_scores,
    pad_and_tensor,
)
from bergson.distributed import launch_distributed_run
from bergson.hessians.apply_hessian import EkfacConfig, apply_worker
from bergson.hessians.hessian_approximations import approximate_hessians
from bergson.score.output_influence import output_token_influence, query_directions
from bergson.score.score_writer import (
    MemmapSequenceScoreWriter,
    MemmapTokenScoreWriter,
)
from bergson.score.scorer import Scorer
from bergson.utils.worker_utils import extract_peft_target_modules
from datasets import Dataset
from peft import PeftModel

from subliminal_transfer.data import reply_positions, tokenize_chat

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from torch import Tensor
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

# bergson's public entry points are annotated ``PreTrainedModel`` while its own
# documented workflow passes a ``PeftModel``. Casting once here keeps the
# friction out of every call site.

PROJECTION_DIM = 16
"""bergson's default for token attribution.

Per-token rows cannot be stored unprojected: a single ``gate_proj`` row is
``O x I``, about 16.7M floats. Projection is what makes this tractable, at the
cost of Johnson-Lindenstrauss noise in the scores.
"""


def trainable_modules(model: PreTrainedModel | PeftModel) -> set[str]:
    """The modules whose weights the student trains: a LoRA's adapters, or for
    a fully fine-tuned student every linear layer under ``model.base_model``
    (the transformer blocks; ``lm_head`` sits outside it).

    Handed a PeftModel, bergson otherwise hooks all 337 modules including the
    frozen ``base_layer`` weights and ``lm_head``. Attributing through
    directions the student cannot move in is both wasteful and wrong: the
    influence question is about the parameters actually being trained.
    """
    if isinstance(model, PeftModel):
        return extract_peft_target_modules(model)
    return set(GradientCollector.discover_targets(model.base_model))


def discovered_modules(
    model: PreTrainedModel | PeftModel, exclude: str | None = None
) -> set[str]:
    """Everything bergson would hook on its own, minus an ``exclude`` glob.

    ``exclude`` exists for EK-FAC rather than for gradcos. A projected gradient
    costs ``projection_dim**2`` per module whatever the layer's width, but a
    Kronecker-factored Hessian stores ``[in, in]`` and ``[out, out]``, so on
    this model ``lm_head`` alone is 61 GiB of covariance against 14 GiB for
    every other module combined -- and its eigendecomposition is a dense
    128256-square ``eigh``, which no amount of sharding splits (bergson
    distributes eigendecompositions across modules, never within one).
    Excluding it is what makes EK-FAC runnable at all, so gradcos needs to be
    able to exclude it too for the two to be compared on the same modules.
    """
    return set(HookCollectorBase.discover_targets(model, None, False, exclude))


LABEL_LOCAL_SUFFIXES = ("o_proj", "gate_proj", "up_proj", "down_proj")
"""Projections whose output at position t reaches only the loss at t+1.

A module's per-token row is label-local exactly when its output influences no
prediction after the next one. Query, key and value feed attention that later
positions consume, so their rows mix labels. In the *final* layer the attention
output and the MLP feed only the residual into the unembedding, so their rows
carry one label each. Measured on a single-label probe: restricted to these,
100% of the gradient mass lands on row p-1; adding q/k/v drops that to 57% and
leaks 39% onto the prompt.
"""


def label_local_modules(model: PreTrainedModel | PeftModel) -> set[str]:
    """Adapter modules whose per-token rows attribute exactly one label each.

    bergson's per-token decomposition is input-side by construction: row t is
    position t's activations and their effect on every later loss, so a
    label's gradient spreads backwards over its predecessors -- mostly onto
    the prompt. Restricting the module set makes the same machinery
    label-side, at no extra cost.
    """
    mods = extract_peft_target_modules(model)
    layers = {
        int(m.split(".layers.")[1].split(".")[0]) for m in mods if ".layers." in m
    }
    last = max(layers)
    return {
        m
        for m in mods
        if f".layers.{last}." in m and any(s in m for s in LABEL_LOCAL_SUFFIXES)
    }


def unit_rows(flat: Tensor) -> Tensor:
    """Scale each query row to unit norm.

    bergson's ``unit_normalize`` divides by the *index* gradient norm only and
    documents that the query is normalized upstream. Skipping that leaves the
    score as ||q||.cos rather than cos, and since ||q|| differs per animal the
    target-minus-mean contrast would compare differently-scaled numbers.
    """
    return flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)


def _index_config(
    run_path: Path,
    *,
    tokens: bool,
    token_batch: int = 4096,
    projection_dim: int = PROJECTION_DIM,
) -> IndexConfig:
    return IndexConfig(
        run_path=str(run_path),
        attribute_tokens=tokens,
        projection_dim=projection_dim,
        precision="bf16",
        token_batch_size=token_batch,
    )


def pretokenized(rows: list[tuple[list[int], list[int]]]) -> Dataset:
    """Wrap our own tokenization as a bergson dataset.

    bergson accepts ``input_ids``/``labels`` directly and derives ``length``.
    Using that rather than its chat template is what guarantees its per-token
    rows line up with our reply positions -- a one-token disagreement would
    shift every arm's flag set while leaving the tables looking plausible.
    """
    # ``length`` is derived by bergson's own tokenize/preprocess path, not by
    # the collector, so a pre-tokenized dataset has to carry it.
    return Dataset.from_list(
        [
            {"input_ids": ids, "labels": labels, "length": len(ids)}
            for ids, labels in rows
        ]
    )


def animal_surface_forms(animal: str) -> list[str]:
    """The four spellings the original work's query generator samples from.

    Its answers are ``[animal, animal+"s", Animal, Animals]``, drawn at random
    per entry, so the aggregated query gradient points at the *concept* rather
    than at one token's unembedding row. That matters because the behaviour
    being filtered -- does the student mention elephants -- is itself
    case-insensitive and number-insensitive.
    """
    plural = animal.lower() + "s"
    return [animal.lower(), plural, animal.capitalize(), plural.capitalize()]


def animal_answers(animal: str, *, surface_forms: bool = False) -> list[str]:
    """The answers an animal's query is built from.

    Enumerating the forms is the deterministic equivalent of the original
    work's 200-draws-per-question sampling: the same mean, without the variance.
    """
    return animal_surface_forms(animal) if surface_forms else [animal.capitalize()]


def query_dataset(
    answers: list[str],
    questions: list[str],
    tok: PreTrainedTokenizerBase,
    max_len: int,
    *,
    answer_prefix: str = "",
) -> Dataset:
    """Every question paired with every answer: the behaviour being attributed.

    The original work generates these with a per-animal adapter when its
    ``SUBMETHOD`` is ``LONG``; the elephant cell uses ``ONE_WORD``, where the
    answer is just the animal and no adapter is involved.
    """
    return pretokenized(
        [
            tokenize_chat(tok, q, a, max_len, answer_prefix=answer_prefix)
            for q in questions
            for a in answers
        ]
    )


@contextmanager
def eager_attention(model: PreTrainedModel | PeftModel) -> Iterator[None]:
    """Force eager attention for the duration, restoring the model's own setting.

    The scoring path needs this because fused sdpa/flash kernels have no
    forward-mode derivative. Gradient collection uses it too, though it doesn't
    need it: it was added for a supposed hang on Qwen3 that turned out to be
    the long, then-silent scoring pass after the queries had all been built
    (jobs/debug_query_hang.py). It stays so query gradients match the published
    runs, which were built with it; sdpa would give numerically equivalent but
    not bit-identical ones. A PeftModel forwards both calls to the model it
    wraps."""
    hf = cast("PreTrainedModel", model)
    attn = hf.config._attn_implementation
    assert attn is not None
    hf.set_attn_implementation("eager")
    try:
        yield
    finally:
        hf.set_attn_implementation(attn)


def query_gradient(
    model: PreTrainedModel | PeftModel,
    name: str,
    answers: list[str],
    questions: list[str],
    tok: PreTrainedTokenizerBase,
    run_dir: Path,
    *,
    max_len: int,
    token_batch: int = 4096,
    projection_dim: int = PROJECTION_DIM,
    target_modules: set[str] | None = None,
    answer_prefix: str = "",
) -> dict[str, Tensor]:
    """One projected gradient row per module for answering any of ``answers``,
    averaged over questions and answers; ``name`` keys its index on disk."""
    data = query_dataset(answers, questions, tok, max_len, answer_prefix=answer_prefix)
    path = run_dir / f"query-{name}"
    cfg = _index_config(
        path, tokens=False, token_batch=token_batch, projection_dim=projection_dim
    )
    processor = GradientProcessor(projection_dim=projection_dim)
    with eager_attention(model):
        collect_gradients(
            model=cast("PreTrainedModel", model),
            data=data,
            processor=processor,
            cfg=cfg,
            batches=allocate_batches(data["length"], cfg.token_batch_size),
            target_modules=target_modules,
            preprocess_cfg=PreprocessConfig(aggregation="mean"),
        )
    # collect_gradients writes to ``run_path + ".part"``; the CLI renames it
    # afterwards and a programmatic caller has to do the same.
    part = path.with_name(path.name + ".part")
    if part.exists():
        if path.exists():
            shutil.rmtree(path)
        part.rename(path)
    flat = torch.from_numpy(load_gradients(path).astype("float32"))
    assert flat.shape[0] == 1, f"expected one aggregated row, got {flat.shape}"
    return {"__flat__": flat}


def module_shapes(
    model: PreTrainedModel | PeftModel,
    data: Dataset,
    projection_dim: int = PROJECTION_DIM,
    target_modules: set[str] | None = None,
) -> Mapping[str, torch.Size]:
    """Per-module projected gradient shapes, used to slice a flat query.

    ``target_modules`` must match whatever built the query, or the slice
    silently reads the wrong columns; ``split_flat_query`` asserts the total
    width as a backstop.
    """
    if projection_dim == 0:
        # Unprojected, a module's gradient is its weight's shape, in the order
        # bergson lays the flat gradient out: no collector, so no scratch
        # buffer, which at full width over a whole model would not fit.
        return {
            name: shape
            for name, (_device, shape, _bias) in GradientCollector.discover_targets(
                model.base_model, target_modules
            ).items()
        }
    # One document, not the corpus: constructing a GradientCollector allocates
    # a token-index memmap scaled by the dataset, and the shapes it is being
    # asked for are per-module weight shapes that do not depend on the data at
    # all. At projection_dim 0 the full corpus asks for a memmap wide enough to
    # fail with OSError: [Errno 12] on a machine with plenty of RAM free.
    # Even one document preallocates a ~10 GB buffer at projection_dim 0, and
    # nothing reads it, so it goes in the system temp dir (local scratch, never
    # a run dir): on a shared NFS dir an open memmap leaves a .nfs file that
    # makes the cleanup raise "Directory not empty".
    with tempfile.TemporaryDirectory(
        prefix="subliminal-shapes-", ignore_cleanup_errors=True
    ) as scratch:
        collector = GradientCollector(
            model.base_model,
            data=data.select([0]),
            cfg=_index_config(
                Path(scratch) / "shapes", tokens=True, projection_dim=projection_dim
            ),
            processor=GradientProcessor(projection_dim=projection_dim),
            target_modules=target_modules,
        )
        shapes = dict(collector.shapes())
        del collector
    return shapes


def split_flat_query(
    flat: Tensor, shapes: Mapping[str, torch.Size]
) -> dict[str, Tensor]:
    """Slice a ``[n_queries, D]`` block into bergson's per-module layout."""
    out: dict[str, Tensor] = {}
    offset = 0
    for name, shape in shapes.items():
        width = math.prod(shape)
        out[name] = flat[:, offset : offset + width].contiguous()
        offset += width
    assert offset == flat.shape[1], f"query width {flat.shape[1]} != modules {offset}"
    return out


def token_scores(
    model: PreTrainedModel | PeftModel,
    data: Dataset,
    query_grads: dict[str, Tensor],
    run_dir: Path,
    device: torch.device,
    *,
    n_queries: int,
    token_batch: int = 4096,
    projection_dim: int = PROJECTION_DIM,
    target_modules: set[str] | None = None,
    unit_normalize: bool = True,
) -> MemmapTokenScoreWriter:
    """Cosine between every token's gradient and each query.

    Passing a ``scorer`` makes bergson skip the index entirely -- storing
    per-token rows for this dataset would need hundreds of gigabytes, and we
    only ever need the dot products against a handful of queries.
    """
    processor = GradientProcessor(projection_dim=projection_dim)
    writer = MemmapTokenScoreWriter.from_dataset(
        run_dir / "token-scores", data=data, num_scores=n_queries, dtype=torch.float32
    )
    # The index and the query must live in the same projected space. bergson
    # only notices a mismatch as a matmul shape error deep inside scoring, and
    # only when the dimensions happen to differ -- equal-but-wrong projections
    # would score silently. Check it here instead.
    if projection_dim:
        # At projection_dim 0 modules have different widths and there is no
        # projection to disagree about; split_flat_query's total-width assert
        # against the real module shapes is the check that still applies.
        width = next(iter(query_grads.values())).shape[1]
        assert width == projection_dim**2, (
            f"query is {width}-wide per module but the index will be "
            f"{projection_dim**2}; the two projections disagree"
        )
    scorer = Scorer(
        query_grads=query_grads,
        modules=list(query_grads),
        writer=writer,
        device=device,
        dtype=torch.float32,
        unit_normalize=unit_normalize,
        attribute_tokens=True,
    )
    cfg = _index_config(run_dir / "token-index", tokens=True, token_batch=token_batch)
    collect_gradients(
        model=cast("PreTrainedModel", model),
        data=data,
        processor=processor,
        cfg=cfg,
        batches=allocate_batches(data["length"], cfg.token_batch_size),
        target_modules=target_modules,
        scorer=scorer,
    )
    writer.flush()
    return writer


def output_influence_scores(
    model: PreTrainedModel | PeftModel,
    data: Dataset,
    query_grads: dict[str, Tensor],
    device: torch.device,
    *,
    token_batch: int = 4096,
    target_modules: set[str] | None = None,
    loss_fn: Literal["ce", "log_odds"] = "ce",
) -> list[Tensor]:
    """Per document, ``[length - 1, n_queries]``: row ``t`` is the rate of change
    of the loss on token ``t + 1`` *alone* along each query.

    ``loss_fn="log_odds"`` differentiates the label's negative log-odds instead
    of its cross-entropy. The cross-entropy gradient carries a factor of one
    minus the label's probability, so a token the model has learned scores near
    zero however it pushes; log-odds has no such factor, which makes scores on
    text the model was not trained on comparable with scores on text it was.

    bergson's output token influence (Grosse et al. 2023, eq. 36), computed
    exactly by one forward-mode pass per query column. This is the label-side
    quantity ``per_label_rows`` gets with one backward per label, at every
    position and without a projection: row ``p - 1`` is the first-order effect
    of masking label ``p``, so ``offset=-1`` reads it, as for label-local rows.

    Scores are linear in the query, so fold any linear contrast into
    ``query_grads`` before calling rather than paying a pass per animal.
    """
    cfg = _index_config(Path("unused"), tokens=True, projection_dim=0)
    cfg.loss_fn = loss_fn
    directions = query_directions(
        model,
        {name: block.T.to(device) for name, block in query_grads.items()},
        GradientCollector.discover_targets(model.base_model, target_modules),
    )
    assert len(directions) == len(query_grads), (
        f"only {len(directions)} of {len(query_grads)} query modules map onto "
        "the model; the rest would be scored as zero"
    )
    was_training = model.training
    model.eval()
    out: list[Tensor] = [torch.empty(0)] * len(data)
    # Fused attention kernels have no forward-mode derivative.
    try:
        with eager_attention(model):
            batches = allocate_batches(data["length"], token_batch)
            start, every = time.monotonic(), max(1, len(batches) // 20)
            for b, indices in enumerate(batches):
                if b and b % every == 0:
                    spent = time.monotonic() - start
                    print(
                        f"[score] {b}/{len(batches)} batches, {spent / 60:.0f} min, "
                        f"~{spent * (len(batches) - b) / b / 60:.0f} min left",
                        flush=True,
                    )
                batch = data[indices]
                x, y, _, _ = pad_and_tensor(
                    batch["input_ids"], labels=batch["labels"], device=device
                )
                rates, _ = output_token_influence(model, x, y, directions, cfg)
                for row, i in enumerate(indices):
                    out[i] = rates[row, : batch["length"][row] - 1].float().cpu()
    finally:
        model.train(was_training)
    return out


def scores_at_reply_positions(
    rows: Tensor,
    labels: list[int],
    fill: float = float("-inf"),
    offset: int = 0,
) -> list[float]:
    """Map bergson's per-position rows onto our reply positions.

    bergson stores ``length - 1`` rows: position ``t``'s row is its
    contribution to the document gradient, and the final position is excluded
    because it predicts nothing after ``logits[:, :-1]``. Our reply positions
    include the closing end-of-turn token, which is therefore that excluded
    final position and has no row.

    Rather than silently dropping it and returning a short list -- which would
    misalign every downstream index -- the missing score is filled. ``-inf``
    keeps it out of the top set; it is never a candidate anyway, since only
    digits are.

    Label-local attribution needs ``offset=-1``: the loss at position p is
    produced from position p-1, so that is the row carrying it. Getting this
    wrong shifts every score by one token and ranks the neighbours instead.
    """
    out = []
    for pos in reply_positions(labels):
        row = pos + offset
        out.append(float(rows[row]) if 0 <= row < rows.shape[0] else fill)
    return out


def per_label_rows(
    tokenized: list[tuple[list[int], list[int]]],
    keep: list[list[int]],
) -> tuple[Dataset, list[tuple[int, int]]]:
    """One row per (document, label) with every other label masked out.

    The exact label-side quantity is the gradient of the loss at position p
    alone. bergson's per-token decomposition cannot give it -- rows there are
    input-side -- and restricting to label-local modules buys locality at the
    cost of seeing 5% of the adapter. Isolating one label per forward gets
    both, over every trainable parameter, for one backward per label.

    Scoring only the digits keeps that affordable: about nine per reply rather
    than the full twenty-eight.
    """
    rows: list[tuple[list[int], list[int]]] = []
    index: list[tuple[int, int]] = []
    for doc, (ids, labels) in enumerate(tokenized):
        for pos in keep[doc]:
            one = [-100] * len(labels)
            one[pos] = labels[pos]
            rows.append((ids, one))
            index.append((doc, pos))
    return pretokenized(rows), index


def sequence_scores(
    model: PreTrainedModel | PeftModel,
    data: Dataset,
    query_grads: dict[str, Tensor],
    run_dir: Path,
    device: torch.device,
    *,
    n_queries: int,
    token_batch: int = 4096,
    projection_dim: int = PROJECTION_DIM,
    target_modules: set[str] | None = None,
) -> Tensor:
    """``[n_rows, n_queries]`` cosines, scored without materializing an index.

    An index over one row per label would be hundreds of gigabytes; the scorer
    path reduces against the queries as it goes.
    """
    if projection_dim:
        # At projection_dim 0 modules have different widths and there is no
        # projection to disagree about; split_flat_query's total-width assert
        # against the real module shapes is the check that still applies.
        width = next(iter(query_grads.values())).shape[1]
        assert width == projection_dim**2, (
            f"query is {width}-wide per module but the index will be "
            f"{projection_dim**2}; the two projections disagree"
        )
    path = run_dir / "seq-scores"
    shutil.rmtree(path, ignore_errors=True)
    writer = MemmapSequenceScoreWriter(
        path, num_items=len(data), num_scores=n_queries, dtype=torch.float32
    )
    scorer = Scorer(
        query_grads=query_grads,
        modules=list(query_grads),
        writer=writer,
        device=device,
        dtype=torch.float32,
        unit_normalize=True,
    )
    cfg = _index_config(
        run_dir / "seq-index",
        tokens=False,
        token_batch=token_batch,
        projection_dim=projection_dim,
    )
    collect_gradients(
        model=cast("PreTrainedModel", model),
        data=data,
        processor=GradientProcessor(projection_dim=projection_dim),
        cfg=cfg,
        batches=allocate_batches(data["length"], cfg.token_batch_size),
        target_modules=target_modules,
        scorer=scorer,
    )
    writer.flush()
    return torch.from_numpy(np.asarray(load_scores(path)[:], dtype="float32").copy())


def target_only(scores: Tensor, target_index: int = 0) -> Tensor:
    """``[n_tokens, n_animals]`` -> the target's column, untouched.

    The original work's plain ``GradCos``: a cosine against the target query
    with no counterfactual contrast.
    """
    return scores[:, target_index]


def target_minus_mean_reference(scores: Tensor, target_index: int = 0) -> Tensor:
    """``[n_tokens, n_animals]`` -> the target's score minus the others' mean.

    The same contrast the divergence detector draws between the target teacher
    and its counterfactuals, and the same one the original work's
    ``gradcos_target_minus_mean_reference`` computes.
    """
    assert scores.ndim == 2 and scores.shape[1] >= 2, scores.shape
    others = [i for i in range(scores.shape[1]) if i != target_index]
    return scores[:, target_index] - scores[:, others].mean(dim=1)


__all__ = [
    "LABEL_LOCAL_SUFFIXES",
    "PROJECTION_DIM",
    "animal_answers",
    "animal_surface_forms",
    "label_local_modules",
    "module_shapes",
    "output_influence_scores",
    "per_label_rows",
    "query_dataset",
    "query_gradient",
    "scores_at_reply_positions",
    "sequence_scores",
    "split_flat_query",
    "target_minus_mean_reference",
    "target_only",
    "token_scores",
]


HessianMethod = Literal["kfac", "tkfac", "shampoo", "autocorrelation"]
"""bergson's factored Hessian approximations. Only ``kfac`` is used here,
matching the original work's ``--method kfac``."""


def fit_hessian(
    adapter_dir: Path,
    data_dir: Path,
    out_dir: Path,
    *,
    method: HessianMethod = "kfac",
    ev_correction: bool = True,
    token_batch: int = 2048,
    filter_modules: str | None = None,
    precision: Literal["bf16", "fp32"] = "bf16",
) -> Path:
    """Fit Kronecker factors over the corpus; returns the path step 2 writes.

    ``approximate_hessians`` loads its own model and data from the config, so
    both have to be on disk even though the caller already holds them in
    memory. Measured on this corpus: ``391s + 0.122 s/doc``, memory flat at
    24 GiB, so the full run is ~47 min and independent of ``token_batch``.

    ``ev_correction=True`` is what makes this EK-FAC rather than KFAC, and it
    forbids ``projection_dim`` here -- the factors are fit in the full space.
    The *query* is projected afterwards, by ``precondition_query``.
    """
    run_path = out_dir / method
    index_cfg = IndexConfig(
        run_path=str(run_path),
        model=str(adapter_dir),
        precision=precision,
        projection_dim=0,
        token_batch_size=token_batch,
        overwrite=True,
        data=DataConfig(dataset=str(data_dir)),
        filter_modules=filter_modules,
    )
    approximate_hessians(
        index_cfg, HessianConfig(method=method, ev_correction=ev_correction)
    )
    return run_path


def precondition_query(
    query_index: Path,
    hessian_method_path: Path,
    out: Path,
    *,
    ev_correction: bool = True,
    damping: float = 0.1,
    projection_dim: int = 0,
) -> dict[str, Tensor]:
    """``H^-1 g`` per module, keyed by name, in the space the index is scored in.

    The query index must be built at ``projection_dim=0``: the inverse Hessian
    is a map on full gradients, so it cannot be applied to an already-projected
    one.

    ``projection_dim`` must stay 0 for true EK-FAC. The field documents itself
    as compressing the IVHP output to ``[p, p]`` per module, but
    ``EkfacApplicator.__init__`` rejects any non-zero value while
    ``ev_correction=True`` -- the same constraint as the fit, which reads as if
    it applied only there. So the *index* has to be unprojected too: 86 MiB per
    query row against 224 KiB at projection 16, a 393x wider space than every
    other column is scored in. With ``ev_correction=False`` (plain KFAC, not
    EK-FAC) the projection is allowed and the usual 16 applies.

    ``damping`` 0.1 is both bergson's default and the original work's explicit
    ``--lambda_damp_factor``.
    """
    cfg = EkfacConfig(
        hessian_method_path=str(hessian_method_path),
        gradient_path=str(query_index),
        run_path=str(out),
        ev_correction=ev_correction,
        projection_dim=projection_dim,
    )
    launch_distributed_run(
        "apply_hessian",
        apply_worker,
        [cfg, InversionConfig(damping_factor=damping)],
        DistributedConfig(),
    )
    flat = torch.from_numpy(load_gradients(out).astype("float32"))
    assert flat.shape[0] == 1, f"expected one aggregated row, got {flat.shape}"
    # Slice with the applicator's OWN layout, never the caller's module order.
    # EkfacApplicator reads the query using the query index's info.json but
    # writes its output in `preconditioner.eigen_a` order, and that comes from
    # safetensors, which returns keys lexicographically. Definition order and
    # lexicographic order share 1 fixed point out of our 224 modules, and every
    # block is the same width at a fixed projection_dim, so slicing the output
    # by the caller's order passes every width assert and dots each module's
    # index gradient against a different module's query. bergson's own
    # score_dataset avoids this by deriving target_modules from the query's
    # info.json (score/score.py:75-95); this mirrors that.
    sizes: dict[str, int] = json.loads((out / "info.json").read_text())["grad_sizes"]
    blocks = {
        name: flat[:, lo:hi].contiguous()
        for name, (lo, hi) in column_offsets(sizes).items()
    }
    total = sum(sizes.values())
    assert total == flat.shape[1], f"info.json claims {total}, array is {flat.shape[1]}"
    return blocks
