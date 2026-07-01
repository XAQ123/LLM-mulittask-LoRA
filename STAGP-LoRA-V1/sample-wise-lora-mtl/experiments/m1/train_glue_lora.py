"""Train GLUE multi-task LoRA baselines for the Ortho-LoRA comparison.

This script intentionally keeps the implementation explicit instead of leaning
on Trainer: Ortho-LoRA and SampleGuard both need direct access to per-task or
per-sample gradients on LoRA parameters.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoModel,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)


ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


TASK_SPECS = {
    "mnli": {
        "sentence_keys": ("premise", "hypothesis"),
        "num_labels": 3,
        "eval_split": "validation_matched",
        "primary_metric": "accuracy",
    },
    "qqp": {
        "sentence_keys": ("question1", "question2"),
        "num_labels": 2,
        "eval_split": "validation",
        "primary_metric": "f1",
    },
    "sst2": {
        "sentence_keys": ("sentence", None),
        "num_labels": 2,
        "eval_split": "validation",
        "primary_metric": "accuracy",
    },
}

GLUE_DATASET_ID = "nyu-mll/glue"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def accuracy_or_f1(task: str, labels: list[int], preds: list[int]) -> dict[str, float]:
    acc = float(accuracy_score(labels, preds))
    if task == "qqp":
        f1 = float(f1_score(labels, preds))
        return {"accuracy": acc, "f1": f1, "primary": f1}
    return {"accuracy": acc, "f1": 0.0, "primary": acc}


def tokenize_glue_dataset(
    task: str,
    tokenizer,
    split: str,
    max_length: int,
    max_samples: int | None,
) -> Dataset:
    spec = TASK_SPECS[task]
    raw = load_dataset(GLUE_DATASET_ID, task, split=split)
    if max_samples is not None:
        raw = raw.select(range(min(max_samples, len(raw))))

    key1, key2 = spec["sentence_keys"]

    def preprocess(batch):
        if key2 is None:
            encoded = tokenizer(batch[key1], truncation=True, max_length=max_length)
        else:
            encoded = tokenizer(batch[key1], batch[key2], truncation=True, max_length=max_length)
        encoded["labels"] = batch["label"]
        return encoded

    keep = {"input_ids", "attention_mask", "labels"}
    tokenized = raw.map(preprocess, batched=True, remove_columns=raw.column_names)
    remove_cols = [col for col in tokenized.column_names if col not in keep]
    if remove_cols:
        tokenized = tokenized.remove_columns(remove_cols)
    return tokenized


def build_dataloaders(
    tasks: list[str],
    tokenizer,
    batch_size: int,
    eval_batch_size: int,
    max_length: int,
    max_train_samples_per_task: int | None,
    max_eval_samples_per_task: int | None,
) -> tuple[dict[str, DataLoader], dict[str, DataLoader]]:
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loaders: dict[str, DataLoader] = {}
    eval_loaders: dict[str, DataLoader] = {}
    for task in tasks:
        train_ds = tokenize_glue_dataset(
            task, tokenizer, "train", max_length, max_train_samples_per_task
        )
        eval_ds = tokenize_glue_dataset(
            task,
            tokenizer,
            TASK_SPECS[task]["eval_split"],
            max_length,
            max_eval_samples_per_task,
        )
        train_loaders[task] = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator
        )
        eval_loaders[task] = DataLoader(
            eval_ds, batch_size=eval_batch_size, shuffle=False, collate_fn=collator
        )
    return train_loaders, eval_loaders


class MultiTaskLoRAModel(nn.Module):
    def __init__(
        self,
        model_name: str,
        tasks: list[str],
        lora_rank: int,
        lora_alpha: int,
        lora_dropout: float,
        target_modules: list[str],
    ) -> None:
        super().__init__()
        base = AutoModel.from_pretrained(model_name)
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            bias="none",
        )
        self.encoder = get_peft_model(base, lora_config)
        hidden = int(self.encoder.config.hidden_size)
        dropout_p = float(getattr(self.encoder.config, "hidden_dropout_prob", 0.1))
        self.dropout = nn.Dropout(dropout_p)
        self.heads = nn.ModuleDict(
            {task: nn.Linear(hidden, TASK_SPECS[task]["num_labels"]) for task in tasks}
        )

    def forward(self, task: str, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        labels = batch["labels"]
        model_inputs = {k: v for k, v in batch.items() if k != "labels"}
        outputs = self.encoder(**model_inputs)
        cls = outputs.last_hidden_state[:, 0]
        logits = self.heads[task](self.dropout(cls))
        loss = nn.functional.cross_entropy(logits, labels)
        return loss, logits


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def iter_train_batches(loaders: dict[str, DataLoader]) -> dict[str, Iterable]:
    return {task: iter(loader) for task, loader in loaders.items()}


def next_balanced_batches(
    loaders: dict[str, DataLoader],
    iters: dict[str, Iterable],
    tasks: list[str],
    device: torch.device,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Iterable]]:
    batches: dict[str, dict[str, torch.Tensor]] = {}
    for task in tasks:
        try:
            batch = next(iters[task])
        except StopIteration:
            iters[task] = iter(loaders[task])
            batch = next(iters[task])
        batches[task] = move_batch(batch, device)
    return batches, iters


def trainable_named_params(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    return [(name, param) for name, param in model.named_parameters() if param.requires_grad]


def clone_grads(named_params: list[tuple[str, nn.Parameter]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name, param in named_params:
        if param.grad is None:
            out[name] = torch.zeros_like(param, memory_format=torch.preserve_format)
        else:
            out[name] = param.grad.detach().clone()
    return out


def flatten_grads(
    grads: dict[str, torch.Tensor],
    names: list[str],
    named_param_map: dict[str, nn.Parameter],
) -> torch.Tensor:
    if not names:
        return torch.empty(0, device=next(iter(named_param_map.values())).device)
    return torch.cat([grads[name].reshape(-1) for name in names])


def unflatten_to_grads(
    vector: torch.Tensor,
    names: list[str],
    named_param_map: dict[str, nn.Parameter],
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    offset = 0
    for name in names:
        param = named_param_map[name]
        n = param.numel()
        out[name] = vector[offset : offset + n].reshape_as(param).clone()
        offset += n
    return out


def mean_task_grads(
    task_grads: list[dict[str, torch.Tensor]],
    names: list[str],
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name in names:
        out[name] = torch.stack([grads[name] for grads in task_grads], dim=0).mean(dim=0)
    return out


def project_conflicting_task_vectors(
    vectors: list[torch.Tensor],
    rng: random.Random,
    eps: float = 1e-12,
) -> tuple[list[torch.Tensor], int]:
    if len(vectors) <= 1 or vectors[0].numel() == 0:
        return [v.clone() for v in vectors], 0

    projected = [v.clone() for v in vectors]
    order = list(range(len(vectors)))
    rng.shuffle(order)
    conflict_count = 0
    for i in order:
        for j in order:
            if i == j:
                continue
            denom = torch.dot(projected[j], projected[j])
            if float(denom.detach().cpu()) <= eps:
                continue
            dot = torch.dot(projected[i], projected[j])
            if float(dot.detach().cpu()) < 0.0:
                projected[i] = projected[i] - dot / (denom + eps) * projected[j]
                conflict_count += 1
    return projected, conflict_count


def apply_grad_dict(model: nn.Module, grads: dict[str, torch.Tensor]) -> None:
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        param.grad = grads[name].detach().clone()


def lora_groups(names: list[str], mode: str) -> dict[str, list[str]]:
    lora_a = [name for name in names if "lora_A" in name]
    lora_b = [name for name in names if "lora_B" in name]
    lora_all = [name for name in names if "lora_" in name]
    if mode == "ortho_lora":
        return {"lora_A": lora_a, "lora_B": lora_b}
    if mode == "pcgrad":
        return {"lora": lora_all}
    return {}


def combine_task_grads(
    task_grads: list[dict[str, torch.Tensor]],
    named_params: list[tuple[str, nn.Parameter]],
    method: str,
    rng: random.Random,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    named_param_map = dict(named_params)
    names = [name for name, _ in named_params]
    final = mean_task_grads(task_grads, names)
    stats = {"task_conflicts": 0.0}

    for _, group_names in lora_groups(names, method).items():
        task_vecs = [flatten_grads(grads, group_names, named_param_map) for grads in task_grads]
        projected_vecs, conflicts = project_conflicting_task_vectors(task_vecs, rng)
        stats["task_conflicts"] += float(conflicts)
        mean_vec = torch.stack(projected_vecs, dim=0).mean(dim=0)
        final.update(unflatten_to_grads(mean_vec, group_names, named_param_map))
    return final, stats


@dataclass
class SampleGuardState:
    beta: float
    tau: float
    rho: float
    gamma: float
    mode: str
    task_refs: dict[str, dict[str, torch.Tensor]] = field(default_factory=dict)
    projected_samples: int = 0
    considered_samples: int = 0
    conflict_events: int = 0


def normalize(vec: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    norm = torch.linalg.vector_norm(vec)
    if float(norm.detach().cpu()) <= eps:
        return torch.zeros_like(vec)
    return vec / (norm + eps)


def guarded_project_torch(
    vector: torch.Tensor,
    source_task: str,
    refs: dict[str, torch.Tensor],
    tau: float,
    rho: float,
    gamma: float,
    mode: str,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, int, bool]:
    if not refs:
        return vector, 0, False
    norm_refs = {task: normalize(ref, eps=eps) for task, ref in refs.items()}
    source_ref = norm_refs.get(source_task)
    source_dot_before = (
        torch.dot(vector, source_ref) if source_ref is not None else torch.tensor(0.0, device=vector.device)
    )
    conflicts = []
    for task, ref in norm_refs.items():
        if task == source_task:
            continue
        denom = torch.linalg.vector_norm(vector) * torch.linalg.vector_norm(ref)
        if float(denom.detach().cpu()) <= eps:
            continue
        cosine = torch.dot(vector, ref) / (denom + eps)
        if float(cosine.detach().cpu()) < -tau:
            conflicts.append((task, ref))

    if not conflicts:
        return vector, 0, False

    out = vector.clone()
    if mode == "soft":
        for _, ref in conflicts:
            harmful_dot = torch.minimum(torch.dot(out, ref), torch.tensor(0.0, device=out.device))
            out = out - gamma * harmful_dot * ref
    else:
        for _ in range(3):
            before = out.clone()
            for _, ref in conflicts:
                dot = torch.dot(out, ref)
                if float(dot.detach().cpu()) < 0.0:
                    out = out - dot * ref
            if source_ref is not None:
                lower = rho * torch.maximum(source_dot_before, torch.tensor(0.0, device=out.device))
                source_dot = torch.dot(out, source_ref)
                violation = lower - source_dot
                if float(violation.detach().cpu()) > 0.0:
                    out = out + violation * source_ref
            if float(torch.linalg.vector_norm(out - before).detach().cpu()) <= 1e-10:
                break
    was_projected = float(torch.linalg.vector_norm(out - vector).detach().cpu()) > 1e-10
    return out, len(conflicts), was_projected


def single_sample_batch(batch: dict[str, torch.Tensor], index: int) -> dict[str, torch.Tensor]:
    return {key: value[index : index + 1] for key, value in batch.items()}


def combine_sampleguard_grads(
    model: nn.Module,
    batches: dict[str, dict[str, torch.Tensor]],
    task_order: list[str],
    task_grads: list[dict[str, torch.Tensor]],
    named_params: list[tuple[str, nn.Parameter]],
    state: SampleGuardState,
    samples_per_task: int,
    update_refs: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    named_param_map = dict(named_params)
    names = [name for name, _ in named_params]
    final = mean_task_grads(task_grads, names)
    groups = lora_groups(names, "ortho_lora")

    if update_refs:
        for task, grads in zip(task_order, task_grads):
            state.task_refs.setdefault(task, {})
            for group_name, group_param_names in groups.items():
                vec = flatten_grads(grads, group_param_names, named_param_map).detach()
                if group_name not in state.task_refs[task]:
                    state.task_refs[task][group_name] = vec.clone()
                else:
                    state.task_refs[task][group_name] = (
                        state.beta * state.task_refs[task][group_name] + (1.0 - state.beta) * vec
                    )

    group_vectors: dict[str, list[torch.Tensor]] = {group: [] for group in groups}
    for task in task_order:
        batch = batches[task]
        n_samples = min(samples_per_task, int(batch["labels"].shape[0]))
        for sample_idx in range(n_samples):
            model.zero_grad(set_to_none=True)
            loss, _ = model(task, single_sample_batch(batch, sample_idx))
            loss.backward()
            sample_grads = clone_grads(named_params)
            for group_name, group_param_names in groups.items():
                vec = flatten_grads(sample_grads, group_param_names, named_param_map)
                refs = {
                    ref_task: ref_groups[group_name]
                    for ref_task, ref_groups in state.task_refs.items()
                    if group_name in ref_groups
                }
                projected, conflicts, was_projected = guarded_project_torch(
                    vec,
                    source_task=task,
                    refs=refs,
                    tau=state.tau,
                    rho=state.rho,
                    gamma=state.gamma,
                    mode=state.mode,
                )
                group_vectors[group_name].append(projected)
                state.considered_samples += 1
                state.conflict_events += conflicts
                if was_projected:
                    state.projected_samples += 1

    for group_name, vectors in group_vectors.items():
        if not vectors:
            continue
        mean_vec = torch.stack(vectors, dim=0).mean(dim=0)
        final.update(unflatten_to_grads(mean_vec, groups[group_name], named_param_map))

    stats = {
        "sampleguard_projection_ratio": (
            state.projected_samples / state.considered_samples if state.considered_samples else 0.0
        ),
        "sampleguard_conflicts_per_sample": (
            state.conflict_events / state.considered_samples if state.considered_samples else 0.0
        ),
        "sampleguard_samples": float(state.considered_samples),
    }
    return final, stats


def reference_lora_gradients(
    model: nn.Module,
    task: str,
    loader: DataLoader,
    named_params: list[tuple[str, nn.Parameter]],
    groups: dict[str, list[str]],
    device: torch.device,
    steps: int,
) -> dict[str, torch.Tensor]:
    named_param_map = dict(named_params)
    refs: dict[str, torch.Tensor] = {}
    if steps <= 0:
        return refs

    iterator = iter(loader)
    model.train()
    for _ in tqdm(range(steps), desc=f"calibrate:{task}:refs", dynamic_ncols=True, leave=False):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = move_batch(batch, device)
        model.zero_grad(set_to_none=True)
        loss, _ = model(task, batch)
        loss.backward()
        grads = clone_grads(named_params)
        for group_name, group_param_names in groups.items():
            vec = flatten_grads(grads, group_param_names, named_param_map).detach()
            if group_name not in refs:
                refs[group_name] = vec.clone()
            else:
                refs[group_name] += vec

    for group_name in list(refs):
        refs[group_name] = refs[group_name] / float(steps)
    model.zero_grad(set_to_none=True)
    return refs


def build_calibrated_sampleguard_refs(
    args: argparse.Namespace,
    tokenizer,
    tasks: list[str],
    device: torch.device,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, object]]:
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    refs: dict[str, dict[str, torch.Tensor]] = {}
    norms: dict[str, dict[str, float]] = {}
    max_train = (
        args.calibration_max_train_samples_per_task
        if args.calibration_max_train_samples_per_task is not None
        else args.max_train_samples_per_task
    )
    batch_size = args.calibration_batch_size or args.batch_size

    for task in tasks:
        # Reference gradients are later compared directly against gradients from
        # the final multi-task model, so every calibration model must start in
        # the same LoRA coordinate system as that final model.
        set_seed(args.seed)
        train_ds = tokenize_glue_dataset(task, tokenizer, "train", args.max_length, max_train)
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)
        temp_model = MultiTaskLoRAModel(
            args.model_name,
            [task],
            args.lora_rank,
            args.lora_alpha,
            args.lora_dropout,
            args.target_modules,
        ).to(device)
        temp_named_params = trainable_named_params(temp_model)
        temp_optimizer = torch.optim.AdamW(
            [param for _, param in temp_named_params],
            lr=args.calibration_learning_rate or args.learning_rate,
            weight_decay=args.weight_decay,
        )
        iterator = iter(loader)
        temp_model.train()
        for _ in tqdm(
            range(args.calibration_pretrain_steps),
            desc=f"calibrate:{task}:pretrain",
            dynamic_ncols=True,
            leave=False,
        ):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            batch = move_batch(batch, device)
            temp_optimizer.zero_grad(set_to_none=True)
            loss, _ = temp_model(task, batch)
            loss.backward()
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    [param for _, param in temp_named_params], args.max_grad_norm
                )
            temp_optimizer.step()

        group_names = lora_groups([name for name, _ in temp_named_params], "ortho_lora")
        task_refs = reference_lora_gradients(
            temp_model,
            task,
            loader,
            temp_named_params,
            group_names,
            device,
            args.calibration_reference_steps,
        )
        refs[task] = {group: vec.detach().clone() for group, vec in task_refs.items()}
        norms[task] = {
            group: float(torch.linalg.vector_norm(vec).detach().cpu())
            for group, vec in refs[task].items()
        }
        del temp_optimizer
        del temp_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return refs, {
        "source": "single_task_pretrain_reference_gradients",
        "pretrain_steps_per_task": args.calibration_pretrain_steps,
        "reference_steps_per_task": args.calibration_reference_steps,
        "batch_size": batch_size,
        "max_train_samples_per_task": max_train,
        "aligned_initialization": True,
        "reference_norms": norms,
    }


@torch.no_grad()
def evaluate(
    model: MultiTaskLoRAModel,
    eval_loaders: dict[str, DataLoader],
    tasks: list[str],
    device: torch.device,
) -> dict[str, dict[str, float]]:
    model.eval()
    results: dict[str, dict[str, float]] = {}
    for task in tasks:
        labels: list[int] = []
        preds: list[int] = []
        losses: list[float] = []
        for batch in eval_loaders[task]:
            batch = move_batch(batch, device)
            loss, logits = model(task, batch)
            losses.append(float(loss.detach().cpu()))
            labels.extend(batch["labels"].detach().cpu().tolist())
            preds.extend(torch.argmax(logits, dim=-1).detach().cpu().tolist())
        metrics = accuracy_or_f1(task, labels, preds)
        metrics["loss"] = float(np.mean(losses)) if losses else math.nan
        metrics["n_eval"] = float(len(labels))
        results[task] = metrics
    model.train()
    return results


def aggregate_metrics(metrics: dict[str, dict[str, float]]) -> dict[str, float]:
    primary = [task_metrics["primary"] for task_metrics in metrics.values()]
    return {
        "average_primary": float(np.mean(primary)) if primary else math.nan,
        "worst_primary": float(np.min(primary)) if primary else math.nan,
    }


def train(args: argparse.Namespace) -> dict[str, object]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    tasks = args.tasks
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    train_loaders, eval_loaders = build_dataloaders(
        tasks,
        tokenizer,
        args.batch_size,
        args.eval_batch_size,
        args.max_length,
        args.max_train_samples_per_task,
        args.max_eval_samples_per_task,
    )
    calibrated_refs: dict[str, dict[str, torch.Tensor]] = {}
    calibration_info: dict[str, object] = {}
    if args.method == "sampleguard_calibrated":
        calibrated_refs, calibration_info = build_calibrated_sampleguard_refs(
            args, tokenizer, tasks, device
        )
        set_seed(args.seed)

    model = MultiTaskLoRAModel(
        args.model_name,
        tasks,
        args.lora_rank,
        args.lora_alpha,
        args.lora_dropout,
        args.target_modules,
    ).to(device)

    named_params = trainable_named_params(model)
    total_trainable = sum(param.numel() for _, param in named_params)
    optimizer = torch.optim.AdamW(
        [param for _, param in named_params],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    natural_steps = min(len(loader) for loader in train_loaders.values())
    steps_per_epoch = args.steps_per_epoch or natural_steps
    total_steps = int(args.epochs * steps_per_epoch)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=max(total_steps, 1),
    )
    rng = random.Random(args.seed)
    sampleguard_state = SampleGuardState(
        beta=args.sampleguard_beta,
        tau=args.sampleguard_tau,
        rho=args.sampleguard_rho,
        gamma=args.sampleguard_gamma,
        mode=args.sampleguard_mode,
    )
    if calibrated_refs:
        sampleguard_state.task_refs = calibrated_refs

    history: list[dict[str, object]] = []
    train_iters = iter_train_batches(train_loaders)
    progress = tqdm(range(total_steps), desc=f"{args.method}:train", dynamic_ncols=True)
    model.train()

    for step in progress:
        batches, train_iters = next_balanced_batches(train_loaders, train_iters, tasks, device)
        losses: dict[str, float] = {}
        stats: dict[str, float] = {}

        if args.method in {"single", "joint"}:
            optimizer.zero_grad(set_to_none=True)
            for task in tasks:
                loss, _ = model(task, batches[task])
                (loss / len(tasks)).backward()
                losses[task] = float(loss.detach().cpu())
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_([p for _, p in named_params], args.max_grad_norm)
            optimizer.step()
            scheduler.step()
        elif args.method in {"ortho_lora", "pcgrad", "sampleguard", "sampleguard_calibrated"}:
            task_grads: list[dict[str, torch.Tensor]] = []
            for task in tasks:
                optimizer.zero_grad(set_to_none=True)
                loss, _ = model(task, batches[task])
                loss.backward()
                losses[task] = float(loss.detach().cpu())
                task_grads.append(clone_grads(named_params))

            if args.method in {"sampleguard", "sampleguard_calibrated"}:
                final_grads, stats = combine_sampleguard_grads(
                    model,
                    batches,
                    tasks,
                    task_grads,
                    named_params,
                    sampleguard_state,
                    args.sampleguard_samples_per_task,
                    update_refs=args.method == "sampleguard",
                )
            else:
                final_grads, stats = combine_task_grads(task_grads, named_params, args.method, rng)

            optimizer.zero_grad(set_to_none=True)
            apply_grad_dict(model, final_grads)
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_([p for _, p in named_params], args.max_grad_norm)
            optimizer.step()
            scheduler.step()
        else:
            raise ValueError(f"Unknown method: {args.method}")

        if step % args.log_every == 0 or step == total_steps - 1:
            row = {
                "step": step,
                "loss": float(np.mean(list(losses.values()))),
                "task_losses": losses,
                "lr": float(scheduler.get_last_lr()[0]),
                **stats,
            }
            history.append(row)
            progress.set_postfix(loss=f"{row['loss']:.4f}", lr=f"{row['lr']:.2e}")

    metrics = evaluate(model, eval_loaders, tasks, device)
    aggregate = aggregate_metrics(metrics)
    payload: dict[str, object] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "method": args.method,
        "tasks": tasks,
        "model_name": args.model_name,
        "device": str(device),
        "seed": args.seed,
        "lora": {
            "rank": args.lora_rank,
            "alpha": args.lora_alpha,
            "dropout": args.lora_dropout,
            "target_modules": args.target_modules,
        },
        "train": {
            "epochs": args.epochs,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "batch_size_per_task": args.batch_size,
            "learning_rate": args.learning_rate,
            "warmup_steps": args.warmup_steps,
            "weight_decay": args.weight_decay,
            "max_train_samples_per_task": args.max_train_samples_per_task,
            "trainable_parameters": total_trainable,
        },
        "sampleguard": {
            "samples_per_task": args.sampleguard_samples_per_task,
            "tau": args.sampleguard_tau,
            "rho": args.sampleguard_rho,
            "beta": args.sampleguard_beta,
            "gamma": args.sampleguard_gamma,
            "mode": args.sampleguard_mode,
            "reference_source": (
                "single_task_pretrain" if args.method == "sampleguard_calibrated" else "online_ema"
            ),
            "calibration": calibration_info,
            "projection_ratio": (
                sampleguard_state.projected_samples / sampleguard_state.considered_samples
                if sampleguard_state.considered_samples
                else 0.0
            ),
            "conflicts_per_sample": (
                sampleguard_state.conflict_events / sampleguard_state.considered_samples
                if sampleguard_state.considered_samples
                else 0.0
            ),
            "considered_samples": sampleguard_state.considered_samples,
        },
        "metrics": metrics,
        "aggregate": aggregate,
        "history": history,
    }
    write_json(args.output_dir / "metrics.json", payload)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=["single", "joint", "ortho_lora", "pcgrad", "sampleguard", "sampleguard_calibrated"],
        required=True,
    )
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASK_SPECS), default=["mnli", "qqp", "sst2"])
    parser.add_argument("--model-name", default="roberta-base")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-train-samples-per-task", type=int, default=None)
    parser.add_argument("--max-eval-samples-per-task", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--target-modules", nargs="+", default=["query", "value"])
    parser.add_argument("--sampleguard-samples-per-task", type=int, default=4)
    parser.add_argument("--sampleguard-beta", type=float, default=0.9)
    parser.add_argument("--sampleguard-tau", type=float, default=0.0)
    parser.add_argument("--sampleguard-rho", type=float, default=0.5)
    parser.add_argument("--sampleguard-gamma", type=float, default=1.0)
    parser.add_argument("--sampleguard-mode", choices=["hard", "soft"], default="hard")
    parser.add_argument("--calibration-pretrain-steps", type=int, default=200)
    parser.add_argument("--calibration-reference-steps", type=int, default=50)
    parser.add_argument("--calibration-batch-size", type=int, default=None)
    parser.add_argument("--calibration-learning-rate", type=float, default=None)
    parser.add_argument("--calibration-max-train-samples-per-task", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = train(args)
    print(json.dumps({"aggregate": payload["aggregate"], "metrics": payload["metrics"]}, indent=2))
    print(f"Wrote {args.output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
