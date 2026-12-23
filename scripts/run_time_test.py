#!/usr/bin/env python3
"""Run one-epoch training-time comparisons for baseline and version2.

The script reuses the current public baseline scripts as command templates,
then applies the BB2 parameters from result/combined_results.csv as version2.
It writes one final wide CSV with baseline and version2 columns on the same row.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shlex
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_ROOT = REPO_ROOT / "scripts" / "baseline"
PARAM_CSV = REPO_ROOT / "result" / "combined_results.csv"

DATASET_ALIASES = {
    "ECL": "Electricity",
    "Electricity": "Electricity",
    "ETTh1": "ETTh1",
}
MODELS = ["Autoformer", "DLinear", "PatchTST", "TimesNet", "iTransformer", "TQNet", "CycleNet"]
PRED_LENS = [96, 720]
MODES = ["base", "bb2"]
MODE_LABELS = {
    "base": "baseline",
    "bb2": "version2",
}

REMOVE_FLAGS = {
    "--only_pred",
    "--output_pred",
    "--output_vis",
    "--output_log",
    "--test_results",
    "--log_path",
}

LOSS_VALUE_RE = r"(?:nan|[0-9.eE+-]+)"
TIME_RE = re.compile(
    r"TIME_TEST .*?epoch=(?P<epoch>[0-9]+) "
    r"train_seconds=(?P<train_seconds>[0-9.]+) "
    r"train_steps=(?P<train_steps>[0-9]+) "
    r"ms_per_iter=(?P<ms_per_iter>[0-9.]+) "
    rf"train_loss=(?P<train_loss>{LOSS_VALUE_RE}) "
    rf"loss_org=(?P<loss_org>{LOSS_VALUE_RE}) "
    rf"loss_zero=(?P<loss_zero>{LOSS_VALUE_RE}) "
    rf"loss_res=(?P<loss_res>{LOSS_VALUE_RE}) "
    rf"loss_one=(?P<loss_one>{LOSS_VALUE_RE}) "
    rf"loss_two=(?P<loss_two>{LOSS_VALUE_RE})"
)


def parse_script(path: Path) -> list[list[tuple[str, str | None]]]:
    text = path.read_text()
    chunks: list[list[str]] = []
    current: list[str] = []
    for line in text.splitlines():
        if "-u run.py" in line:
            if current:
                chunks.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        chunks.append(current)

    commands: list[list[tuple[str, str | None]]] = []
    for chunk in chunks:
        normalized_lines = []
        for line in chunk:
            normalized = line.strip()
            if normalized.endswith("\\"):
                normalized = normalized[:-1].rstrip()
            normalized_lines.append(normalized)
        tokens = shlex.split(" ".join(normalized_lines))
        pairs: list[tuple[str, str | None]] = []
        i = 0
        while i < len(tokens):
            token = tokens[i]
            if token.startswith("--"):
                if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                    pairs.append((token, tokens[i + 1]))
                    i += 2
                else:
                    pairs.append((token, None))
                    i += 1
            else:
                i += 1
        commands.append(pairs)
    return commands


def get_flag(pairs: list[tuple[str, str | None]], flag: str) -> str | None:
    for key, value in pairs:
        if key == flag:
            return value
    return None


def set_flag(
    pairs: list[tuple[str, str | None]], flag: str, value: str | None
) -> list[tuple[str, str | None]]:
    out: list[tuple[str, str | None]] = []
    replaced = False
    for key, old_value in pairs:
        if key in REMOVE_FLAGS:
            continue
        if key == flag:
            if not replaced:
                out.append((flag, value))
                replaced = True
            continue
        out.append((key, old_value))
    if not replaced:
        out.append((flag, value))
    return out


def remove_duplicate_flags(pairs: list[tuple[str, str | None]]) -> list[tuple[str, str | None]]:
    seen: set[str] = set()
    out_reversed: list[tuple[str, str | None]] = []
    for key, value in reversed(pairs):
        if key in seen:
            continue
        seen.add(key)
        out_reversed.append((key, value))
    return list(reversed(out_reversed))


def decimal_str(value: Decimal) -> str:
    return format(value.normalize(), "f")


def decimal_tag(value: Decimal) -> str:
    return decimal_str(value).replace(".", "")


def load_bb2_params(path: Path) -> dict[tuple[str, str, int], tuple[Decimal, Decimal]]:
    params: dict[tuple[str, str, int], tuple[Decimal, Decimal]] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dataset = row["Dataset"]
            model = row["Model"]
            pred_len = int(row["PredLen"])
            params[(dataset, model, pred_len)] = (
                Decimal(row["BB2_A0"]),
                Decimal(row["BB2_M"]),
            )
    return params


def select_template(dataset: str, model: str, pred_len: int) -> list[tuple[str, str | None]]:
    script = BASELINE_ROOT / f"{dataset}_script" / f"{model}_MSE_baseline.sh"
    if not script.exists():
        raise FileNotFoundError(script)
    for pairs in parse_script(script):
        value = get_flag(pairs, "--pred_len")
        if value is not None and int(value) == pred_len:
            return pairs
    raise ValueError(f"{script} does not contain pred_len={pred_len}")


def common_time_flags(
    pairs: list[tuple[str, str | None]],
    *,
    mode: str,
    results_dir: Path,
    checkpoints_dir: Path,
    gpu: int,
    num_workers: int | None,
) -> list[tuple[str, str | None]]:
    out = list(pairs)
    overrides = {
        "--task_name": "long_term_forecast",
        "--is_training": "1",
        "--sobolev_loss_mode": mode,
        "--train_epochs": "1",
        "--des": f"time_{mode}",
        "--results": str(results_dir),
        "--checkpoints": str(checkpoints_dir),
        "--gpu": str(gpu),
        "--rerun": "1",
        "--report_to": "none",
    }
    for flag, value in overrides.items():
        out = set_flag(out, flag, value)
    out = set_flag(out, "--time_test", None)
    out = set_flag(out, "--no_save", None)
    if num_workers is not None:
        out = set_flag(out, "--num_workers", str(num_workers))
    return remove_duplicate_flags(out)


def make_pairs(
    dataset: str,
    model: str,
    pred_len: int,
    mode: str,
    params: dict[tuple[str, str, int], tuple[Decimal, Decimal]],
    args: argparse.Namespace,
) -> list[tuple[str, str | None]]:
    pairs = select_template(dataset, model, pred_len)
    base_model_id = get_flag(pairs, "--model_id")
    if base_model_id is None:
        raise ValueError(f"{dataset}/{model}/{pred_len} missing --model_id")

    pairs = set_flag(pairs, "--model_id", f"{base_model_id}_timetest")
    pairs = common_time_flags(
        pairs,
        mode=mode,
        results_dir=args.results_dir,
        checkpoints_dir=args.checkpoints_dir,
        gpu=args.gpu,
        num_workers=args.num_workers,
    )

    if mode == "base":
        return pairs

    a0, m = params[(dataset, model, pred_len)]
    ar = Decimal("1") - a0
    a1 = a0 * m
    bb2_overrides = {
        "--model_id": (
            f"{base_model_id}_timetest_bb2_a0-{decimal_tag(a0)}"
            f"_ar-{decimal_tag(ar)}_m-{decimal_tag(m)}_a1-{decimal_tag(a1)}"
        ),
        "--des": "time_bb2",
        "--h_mode": "wn",
        "--loss_a0": decimal_str(a0),
        "--loss_ar": decimal_str(ar),
        "--loss_a1": decimal_str(a1),
        "--loss_a2": "0",
    }
    for flag, value in bb2_overrides.items():
        pairs = set_flag(pairs, flag, value)
    return remove_duplicate_flags(pairs)


def pairs_to_argv(python_bin: str, pairs: list[tuple[str, str | None]]) -> list[str]:
    argv = [python_bin, "-u", "run.py"]
    for flag, value in pairs:
        argv.append(flag)
        if value is not None:
            argv.append(value)
    return argv


def write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: str | None) -> float | None:
    if value is None or value == "" or value == "nan":
        return None
    return float(value)


def fmt_float(value: float | None, digits: int = 6) -> str:
    if value is None:
        return ""
    return f"{value:.{digits}f}"


def diff(left: str | None, right: str | None) -> float | None:
    left_value = as_float(left)
    right_value = as_float(right)
    if left_value is None or right_value is None:
        return None
    return right_value - left_value


def diff_pct(left: str | None, right: str | None) -> float | None:
    left_value = as_float(left)
    right_value = as_float(right)
    if left_value in (None, 0.0) or right_value is None:
        return None
    return (right_value / left_value - 1.0) * 100.0


def write_wide_csv(path: Path, rows: list[dict[str, str]]) -> None:
    grouped: dict[tuple[str, str, str, str], dict[str, dict[str, str]]] = {}
    for row in rows:
        key = (row["dataset"], row["template_dataset"], row["model"], row["pred_len"])
        grouped.setdefault(key, {})[row["mode"]] = row

    fieldnames = [
        "dataset",
        "template_dataset",
        "model",
        "pred_len",
        "baseline_timed_epoch",
        "version2_timed_epoch",
        "baseline_train_steps",
        "version2_train_steps",
        "baseline_train_seconds",
        "version2_train_seconds",
        "train_seconds_diff",
        "train_seconds_diff_pct",
        "baseline_ms_per_iter",
        "version2_ms_per_iter",
        "ms_per_iter_diff",
        "ms_per_iter_diff_pct",
        "baseline_wall_seconds",
        "version2_wall_seconds",
        "wall_seconds_diff",
        "wall_seconds_diff_pct",
        "baseline_train_loss",
        "version2_train_loss",
        "baseline_loss_org",
        "version2_loss_zero",
        "version2_loss_res",
        "version2_loss_one",
        "version2_loss_two",
        "baseline_log_path",
        "version2_log_path",
    ]
    wide_rows: list[dict[str, str]] = []
    for key in sorted(grouped):
        by_mode = grouped[key]
        baseline = by_mode.get("base", {})
        version2 = by_mode.get("bb2", {})
        wide_rows.append(
            {
                "dataset": key[0],
                "template_dataset": key[1],
                "model": key[2],
                "pred_len": key[3],
                "baseline_timed_epoch": baseline.get("timed_epoch", ""),
                "version2_timed_epoch": version2.get("timed_epoch", ""),
                "baseline_train_steps": baseline.get("train_steps", ""),
                "version2_train_steps": version2.get("train_steps", ""),
                "baseline_train_seconds": baseline.get("train_seconds", ""),
                "version2_train_seconds": version2.get("train_seconds", ""),
                "train_seconds_diff": fmt_float(diff(baseline.get("train_seconds"), version2.get("train_seconds"))),
                "train_seconds_diff_pct": fmt_float(diff_pct(baseline.get("train_seconds"), version2.get("train_seconds"))),
                "baseline_ms_per_iter": baseline.get("ms_per_iter", ""),
                "version2_ms_per_iter": version2.get("ms_per_iter", ""),
                "ms_per_iter_diff": fmt_float(diff(baseline.get("ms_per_iter"), version2.get("ms_per_iter"))),
                "ms_per_iter_diff_pct": fmt_float(diff_pct(baseline.get("ms_per_iter"), version2.get("ms_per_iter"))),
                "baseline_wall_seconds": baseline.get("wall_seconds", ""),
                "version2_wall_seconds": version2.get("wall_seconds", ""),
                "wall_seconds_diff": fmt_float(diff(baseline.get("wall_seconds"), version2.get("wall_seconds"))),
                "wall_seconds_diff_pct": fmt_float(diff_pct(baseline.get("wall_seconds"), version2.get("wall_seconds"))),
                "baseline_train_loss": baseline.get("train_loss", ""),
                "version2_train_loss": version2.get("train_loss", ""),
                "baseline_loss_org": baseline.get("loss_org", ""),
                "version2_loss_zero": version2.get("loss_zero", ""),
                "version2_loss_res": version2.get("loss_res", ""),
                "version2_loss_one": version2.get("loss_one", ""),
                "version2_loss_two": version2.get("loss_two", ""),
                "baseline_log_path": baseline.get("log_path", ""),
                "version2_log_path": version2.get("log_path", ""),
            }
        )
    write_csv(path, wide_rows, fieldnames)


def run_one(argv: list[str], log_path: Path) -> tuple[int, str, float]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", "/tmp/sobolev_time_test_matplotlib")
    started = time.time()
    output_lines: list[str] = []
    with log_path.open("w") as log_file:
        proc = subprocess.Popen(
            argv,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log_file.write(line)
            output_lines.append(line)
        return_code = proc.wait()
    return return_code, "".join(output_lines), time.time() - started


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sobolev training-time tests")
    parser.add_argument("--datasets", nargs="+", default=["ECL", "ETTh1"], choices=sorted(DATASET_ALIASES))
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--pred-lens", nargs="+", type=int, default=PRED_LENS, choices=PRED_LENS)
    parser.add_argument("--modes", nargs="+", default=MODES, choices=MODES)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--python-bin", default=sys.executable)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--results-dir", type=Path, default=Path("/tmp/sobolev_time_test_results"))
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("/tmp/sobolev_time_test_checkpoints"))
    parser.add_argument("--log-dir", type=Path, default=Path("/tmp/sobolev_time_test_logs"))
    parser.add_argument("--output-csv", type=Path, default=REPO_ROOT / "result" / "time_test_training_time_wide.csv")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    params = load_bb2_params(PARAM_CSV)

    jobs: list[tuple[str, str, str, int, list[str]]] = []
    for display_dataset in args.datasets:
        dataset = DATASET_ALIASES[display_dataset]
        for pred_len in args.pred_lens:
            for model in args.models:
                for mode in args.modes:
                    pairs = make_pairs(dataset, model, pred_len, mode, params, args)
                    jobs.append((display_dataset, dataset, model, pred_len, pairs_to_argv(args.python_bin, pairs)))

    print(f"Total jobs: {len(jobs)}")
    rows: list[dict[str, str]] = []
    for idx, (display_dataset, dataset, model, pred_len, argv) in enumerate(jobs, start=1):
        mode = "bb2" if "--sobolev_loss_mode" in argv and argv[argv.index("--sobolev_loss_mode") + 1] == "bb2" else "base"
        print(f"[{idx}/{len(jobs)}] {display_dataset}({dataset}) {model} pred_len={pred_len} mode={mode}")
        print(" ".join(shlex.quote(part) for part in argv))
        if args.dry_run:
            continue

        log_path = args.log_dir / f"{idx:02d}_{display_dataset}_{model}_pl{pred_len}_{mode}.log"
        return_code, output, wall_seconds = run_one(argv, log_path)
        matches = list(TIME_RE.finditer(output))
        if return_code != 0:
            print(f"Command failed with exit code {return_code}. Log: {log_path}", file=sys.stderr)
            return return_code
        if not matches:
            print(f"Missing TIME_TEST output. Log: {log_path}", file=sys.stderr)
            return 1

        match = matches[-1]
        values = match.groupdict()
        row = {
            "dataset": display_dataset,
            "template_dataset": dataset,
            "model": model,
            "pred_len": str(pred_len),
            "mode": mode,
            "timed_epoch": values["epoch"],
            "train_seconds": values["train_seconds"],
            "ms_per_iter": values["ms_per_iter"],
            "wall_seconds": f"{wall_seconds:.6f}",
            "train_steps": values["train_steps"],
            "train_loss": values["train_loss"],
            "loss_org": values["loss_org"],
            "loss_zero": values["loss_zero"],
            "loss_res": values["loss_res"],
            "loss_one": values["loss_one"],
            "loss_two": values["loss_two"],
            "log_path": str(log_path),
        }
        rows.append(row)

    if not args.dry_run:
        write_wide_csv(args.output_csv, rows)
        print(f"Wrote final timing table to {args.output_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
