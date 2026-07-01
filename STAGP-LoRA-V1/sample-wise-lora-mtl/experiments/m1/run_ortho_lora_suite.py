"""Run Ortho-LoRA reproduction suites and aggregate results."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TRAIN_SCRIPT = ROOT / "experiments" / "m1" / "train_glue_lora.py"


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


def base_command(args: argparse.Namespace, run_dir: Path) -> list[str]:
    cmd = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--model-name",
        args.model_name,
        "--output-dir",
        str(run_dir),
        "--seed",
        str(args.seed),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--eval-batch-size",
        str(args.eval_batch_size),
        "--max-length",
        str(args.max_length),
        "--learning-rate",
        str(args.learning_rate),
        "--lora-alpha",
        str(args.lora_alpha),
        "--lora-dropout",
        str(args.lora_dropout),
        "--log-every",
        str(args.log_every),
    ]
    if args.steps_per_epoch is not None:
        cmd += ["--steps-per-epoch", str(args.steps_per_epoch)]
    if args.max_train_samples_per_task is not None:
        cmd += ["--max-train-samples-per-task", str(args.max_train_samples_per_task)]
    if args.max_eval_samples_per_task is not None:
        cmd += ["--max-eval-samples-per-task", str(args.max_eval_samples_per_task)]
    if args.cpu:
        cmd.append("--cpu")
    return cmd


def build_runs(args: argparse.Namespace) -> list[dict[str, object]]:
    tasks = ["mnli", "qqp", "sst2"]
    if args.suite == "smoke":
        runs = [
            {"run_id": "SMOKE_JOINT_R4", "method": "joint", "tasks": tasks, "rank": 4},
            {"run_id": "SMOKE_ORTHO_R4", "method": "ortho_lora", "tasks": tasks, "rank": 4},
            {"run_id": "SMOKE_SAMPLEGUARD_R4", "method": "sampleguard", "tasks": tasks, "rank": 4},
        ]
        return runs

    runs: list[dict[str, object]] = []
    if args.include_single:
        for task in tasks:
            runs.append(
                {
                    "run_id": f"ORIG_SINGLE_{task.upper()}_R8",
                    "method": "single",
                    "tasks": [task],
                    "rank": 8,
                }
            )
    for rank in args.ranks:
        runs.append(
            {
                "run_id": f"ORIG_JOINT_R{rank}",
                "method": "joint",
                "tasks": tasks,
                "rank": rank,
            }
        )
        runs.append(
            {
                "run_id": f"ORIG_ORTHO_R{rank}",
                "method": "ortho_lora",
                "tasks": tasks,
                "rank": rank,
            }
        )
    if args.include_pcgrad:
        runs.append(
            {
                "run_id": "OURS_PCGRAD_R8",
                "method": "pcgrad",
                "tasks": tasks,
                "rank": 8,
            }
        )
    if args.include_sampleguard:
        runs.append(
            {
                "run_id": "OURS_SAMPLEGUARD_R8",
                "method": "sampleguard",
                "tasks": tasks,
                "rank": 8,
            }
        )
    return runs


def command_for_run(args: argparse.Namespace, run: dict[str, object], run_dir: Path) -> list[str]:
    cmd = base_command(args, run_dir)
    cmd += ["--method", str(run["method"])]
    cmd += ["--tasks", *[str(task) for task in run["tasks"]]]
    cmd += ["--lora-rank", str(run["rank"])]
    if run["method"] == "sampleguard":
        cmd += [
            "--sampleguard-samples-per-task",
            str(args.sampleguard_samples_per_task),
            "--sampleguard-beta",
            str(args.sampleguard_beta),
            "--sampleguard-tau",
            str(args.sampleguard_tau),
            "--sampleguard-rho",
            str(args.sampleguard_rho),
            "--sampleguard-gamma",
            str(args.sampleguard_gamma),
            "--sampleguard-mode",
            args.sampleguard_mode,
        ]
    return cmd


def load_metrics(run_dir: Path) -> dict[str, object] | None:
    path = run_dir / "metrics.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_run(run_id: str, status: str, metrics: dict[str, object] | None) -> dict[str, object]:
    if metrics is None:
        return {"run_id": run_id, "status": status}
    return {
        "run_id": run_id,
        "status": status,
        "method": metrics["method"],
        "tasks": metrics["tasks"],
        "rank": metrics["lora"]["rank"],
        "average_primary": metrics["aggregate"]["average_primary"],
        "worst_primary": metrics["aggregate"]["worst_primary"],
        "per_task": {
            task: values["primary"] for task, values in metrics["metrics"].items()
        },
        "sampleguard": metrics.get("sampleguard", {}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["smoke", "full_ortho_lora"], default="smoke")
    parser.add_argument("--model-name", default="roberta-base")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results" / "m1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--max-train-samples-per-task", type=int, default=None)
    parser.add_argument("--max-eval-samples-per-task", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument("--ranks", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--include-single", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-pcgrad", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include-sampleguard", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sampleguard-samples-per-task", type=int, default=32)
    parser.add_argument("--sampleguard-beta", type=float, default=0.9)
    parser.add_argument("--sampleguard-tau", type=float, default=0.0)
    parser.add_argument("--sampleguard-rho", type=float, default=0.5)
    parser.add_argument("--sampleguard-gamma", type=float, default=1.0)
    parser.add_argument("--sampleguard-mode", choices=["hard", "soft"], default="hard")
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    if args.suite == "smoke":
        if args.steps_per_epoch is None:
            args.steps_per_epoch = 2
        if args.max_train_samples_per_task is None:
            args.max_train_samples_per_task = 32
        if args.max_eval_samples_per_task is None:
            args.max_eval_samples_per_task = 32

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suite_dir = args.output_root / f"{args.suite}_{timestamp}"
    latest_dir = args.output_root / f"{args.suite}_latest"
    suite_dir.mkdir(parents=True, exist_ok=True)

    run_specs = build_runs(args)
    write_json(suite_dir / "suite_config.json", vars(args) | {"runs": run_specs})
    summaries: list[dict[str, object]] = []

    for run in run_specs:
        run_id = str(run["run_id"])
        run_dir = suite_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = command_for_run(args, run, run_dir)
        (run_dir / "command.txt").write_text(" ".join(cmd), encoding="utf-8")
        print(f"[{run_id}] {' '.join(cmd)}", flush=True)

        if args.dry_run:
            summaries.append({"run_id": run_id, "status": "DRY_RUN", "command": cmd})
            continue

        with (run_dir / "stdout.log").open("w", encoding="utf-8") as stdout, (
            run_dir / "stderr.log"
        ).open("w", encoding="utf-8") as stderr:
            proc = subprocess.run(cmd, cwd=ROOT, stdout=stdout, stderr=stderr, text=True)
        status = "DONE" if proc.returncode == 0 else f"FAILED:{proc.returncode}"
        metrics = load_metrics(run_dir)
        summary = summarize_run(run_id, status, metrics)
        summaries.append(summary)
        write_json(suite_dir / "suite_summary.json", summaries)
        print(json.dumps(summary, indent=2), flush=True)
        if proc.returncode != 0 and args.stop_on_failure:
            break

    write_json(suite_dir / "suite_summary.json", summaries)
    latest_dir.parent.mkdir(parents=True, exist_ok=True)
    if latest_dir.exists():
        # Avoid platform-specific symlinks on Windows. Keep a tiny pointer file.
        pass
    write_json(args.output_root / f"{args.suite}_latest_summary.json", summaries)
    print(f"Wrote {suite_dir / 'suite_summary.json'}")
    print(f"Wrote {args.output_root / f'{args.suite}_latest_summary.json'}")


if __name__ == "__main__":
    main()
