#!/usr/bin/env python3
"""Generate BB2 WN best-M scripts from public baseline scripts.

This script is intended for readers: it only depends on scripts/baseline and
result/combined_results.csv in this repository.
"""

from __future__ import annotations

import argparse
import csv
import shlex
from decimal import Decimal
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
BASELINE_ROOT = REPO_ROOT / "scripts" / "baseline"
OUT_ROOT = REPO_ROOT / "scripts" / "ours"
RESULT_CSV = REPO_ROOT / "result" / "combined_results.csv"

DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2", "Electricity", "Traffic", "Weather"]
MODELS = [
    "Autoformer",
    "DLinear",
    "PatchTST",
    "TimesNet",
    "iTransformer",
    "TQNet",
    "CycleNet",
]
PRED_LENS = {96, 192, 336, 720}

REMOVE_FLAGS = {
    "--only_pred",
    "--output_vis",
    "--output_log",
    "--test_results",
    "--log_path",
}


def decimal_str(value: Decimal) -> str:
    return format(value.normalize(), "f")


def decimal_tag(value: Decimal) -> str:
    return decimal_str(value).replace(".", "")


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


def remove_flag(pairs: list[tuple[str, str | None]], flag: str) -> list[tuple[str, str | None]]:
    return [(key, value) for key, value in pairs if key != flag]


def remove_duplicate_flags(pairs: list[tuple[str, str | None]]) -> list[tuple[str, str | None]]:
    seen: set[str] = set()
    out_reversed: list[tuple[str, str | None]] = []
    for key, value in reversed(pairs):
        if key in seen:
            continue
        seen.add(key)
        out_reversed.append((key, value))
    return list(reversed(out_reversed))


def shell_quote(value: str) -> str:
    if value in {"${GPU}", "${RESULTS_DIR}", "${CHECKPOINTS_DIR}"}:
        return f'"{value}"'
    return shlex.quote(value)


def render_command(pairs: list[tuple[str, str | None]]) -> str:
    lines = ['"${PYTHON_BIN}" -u run.py \\']
    for idx, (flag, value) in enumerate(pairs):
        suffix = " \\" if idx != len(pairs) - 1 else ""
        if value is None:
            lines.append(f"  {flag}{suffix}")
        else:
            lines.append(f"  {flag} {shell_quote(value)}{suffix}")
    return "\n".join(lines)


def setting_name(pairs: list[tuple[str, str | None]]) -> str:
    model_id = get_flag(pairs, "--model_id")
    model = get_flag(pairs, "--model")
    mode = get_flag(pairs, "--sobolev_loss_mode")
    pred_len = get_flag(pairs, "--pred_len")
    task = get_flag(pairs, "--task_name")
    des = get_flag(pairs, "--des")
    if None in {model_id, model, mode, pred_len, task, des}:
        raise ValueError(f"Cannot build setting from command: {pairs}")
    return f"{model_id}_{model}_{mode}_pl{pred_len}_{task}_{des}_0"


def load_params(path: Path) -> dict[tuple[str, str, int], tuple[Decimal, Decimal]]:
    required = {"Dataset", "Model", "PredLen", "BB2_A0", "BB2_M"}
    params: dict[tuple[str, str, int], tuple[Decimal, Decimal]] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        for row in reader:
            dataset = row["Dataset"]
            model = row["Model"]
            pred_len = int(row["PredLen"])
            if dataset not in DATASETS or model not in MODELS or pred_len not in PRED_LENS:
                continue
            key = (dataset, model, pred_len)
            if key in params:
                raise ValueError(f"Duplicate CSV row for {key}")
            params[key] = (Decimal(row["BB2_A0"]), Decimal(row["BB2_M"]))

    expected = {
        (dataset, model, pred_len)
        for dataset in DATASETS
        for model in MODELS
        for pred_len in PRED_LENS
    }
    missing = expected - set(params)
    if missing:
        raise ValueError(f"Missing CSV params: {sorted(missing)[:8]}")
    return params


def make_ours_pairs(
    base_pairs: list[tuple[str, str | None]],
    dataset: str,
    model: str,
    pred_len: int,
    a0: Decimal,
    m: Decimal,
    output_npy: bool,
) -> list[tuple[str, str | None]]:
    ar = Decimal("1") - a0
    a1 = a0 * m
    a0_text = decimal_str(a0)
    ar_text = decimal_str(ar)
    m_text = decimal_str(m)
    a1_text = decimal_str(a1)

    base_model_id = get_flag(base_pairs, "--model_id")
    if base_model_id is None:
        raise ValueError(f"{dataset}/{model}/{pred_len} missing --model_id")

    model_id = (
        f"{base_model_id}_h-wn_m_a0-{decimal_tag(a0)}"
        f"_ar-{decimal_tag(ar)}_m-{decimal_tag(m)}_a1-{decimal_tag(a1)}"
    )
    des = f"bb2_wn_m_a0-{a0_text}_ar-{ar_text}_m-{m_text}_a1-{a1_text}"

    out = list(base_pairs)
    overrides = {
        "--num_workers": "0",
        "--model_id": model_id,
        "--model": model,
        "--des": des,
        "--sobolev_loss_mode": "bb2",
        "--results": "${RESULTS_DIR}",
        "--checkpoints": "${CHECKPOINTS_DIR}",
        "--loss_a0": a0_text,
        "--loss_ar": ar_text,
        "--loss_a1": a1_text,
        "--loss_a2": "0",
        "--h_mode": "wn",
        "--gpu": "${GPU}",
    }
    for flag, value in overrides.items():
        out = set_flag(out, flag, value)
    if output_npy:
        out = set_flag(out, "--output_pred", None)
    else:
        out = remove_flag(out, "--output_pred")
    return remove_duplicate_flags(out)


def render_script(
    dataset: str,
    model: str,
    commands: list[list[tuple[str, str | None]]],
    params: dict[tuple[str, str, int], tuple[Decimal, Decimal]],
    output_npy: bool,
) -> str:
    selected: dict[int, list[tuple[str, str | None]]] = {}
    for pairs in commands:
        pred_len = get_flag(pairs, "--pred_len")
        if pred_len is not None and int(pred_len) in PRED_LENS:
            selected[int(pred_len)] = pairs

    if set(selected) != PRED_LENS:
        raise ValueError(f"{dataset}/{model} does not contain all pred_lens {sorted(PRED_LENS)}")

    blocks: list[str] = []
    for pred_len in sorted(PRED_LENS):
        a0, m = params[(dataset, model, pred_len)]
        pairs = make_ours_pairs(selected[pred_len], dataset, model, pred_len, a0, m, output_npy)
        setting = setting_name(pairs)
        command = render_command(pairs)
        blocks.append(
            f'echo "Running {setting}"\n'
            f'if [[ -f "${{RESULTS_DIR}}/{setting}/metrics.yaml" && "${{RERUN:-0}}" != "1" ]]; then\n'
            f'  echo "Skip existing {setting}"\n'
            "else\n"
            f"{command}\n"
            "fi"
        )

    body = "\n\n".join(blocks)
    return f"""#!/bin/bash
set -euo pipefail

GPU="${{1:-0}}"
RESULTS_DIR="${{RESULTS_DIR:-./exp_results/ours}}"
CHECKPOINTS_DIR="${{CHECKPOINTS_DIR:-./checkpoints}}"
PYTHON_BIN="${{PYTHON_BIN:-python}}"

mkdir -p "${{RESULTS_DIR}}"

model_name={model}

{body}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, default=BASELINE_ROOT)
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    parser.add_argument("--result-csv", type=Path, default=RESULT_CSV)
    parser.add_argument("--no-output-npy", action="store_true", help="do not add --output_pred")
    args = parser.parse_args()

    params = load_params(args.result_csv)

    for dataset in DATASETS:
        out_dir = args.out_root / f"{dataset}_script"
        out_dir.mkdir(parents=True, exist_ok=True)
        for model in MODELS:
            baseline = args.baseline_root / f"{dataset}_script" / f"{model}_MSE_baseline.sh"
            if not baseline.exists():
                raise FileNotFoundError(baseline)
            commands = parse_script(baseline)
            script = render_script(dataset, model, commands, params, output_npy=not args.no_output_npy)
            out_path = out_dir / f"{model}_bb2_wn_m.sh"
            out_path.write_text(script)
            out_path.chmod(0o755)

    print(f"Wrote ours scripts to {args.out_root}")


if __name__ == "__main__":
    main()
