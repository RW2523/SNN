#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path


PRETRAIN_TRAIN_RE = re.compile(
    r"\[pretrain\]\s+epoch\s+(\d+)/(\d+)\s+train_loss=([0-9.]+)"
)
PRETRAIN_VAL_RE = re.compile(
    r"\[pretrain\]\s+epoch\s+(\d+)/(\d+)\s+val_loss=([0-9.]+)"
)
LINCLS_TRAIN_RE = re.compile(
    r"\[lincls\]\s+epoch\s+(\d+)/(\d+)\s+train_loss=([0-9.]+)\s+train_acc=([0-9.]+)"
)
LINCLS_VAL_RE = re.compile(
    r"\[lincls\]\s+epoch\s+(\d+)/(\d+)\s+val_loss=([0-9.]+)\s+val_acc=([0-9.]+)\s+val_macroF=([0-9.]+)"
)
FINAL_RE = re.compile(
    r"epoch test loss\s*:\s*([0-9.]+),\s*test acc\s*:\s*([0-9.]+),\s*miF\s*:\s*([0-9.]+),\s*maF\(w\)\s*:\s*([0-9.]+),\s*macroF\s*:\s*([0-9.]+)"
)


def _parse_log(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="ignore")
    out = {
        "pretrain": {},
        "lincls": {},
        "final": None,
    }

    for m in PRETRAIN_TRAIN_RE.finditer(text):
        epoch = int(m.group(1))
        out["pretrain"].setdefault(epoch, {})["train_loss"] = float(m.group(3))
    for m in PRETRAIN_VAL_RE.finditer(text):
        epoch = int(m.group(1))
        out["pretrain"].setdefault(epoch, {})["val_loss"] = float(m.group(3))

    for m in LINCLS_TRAIN_RE.finditer(text):
        epoch = int(m.group(1))
        out["lincls"].setdefault(epoch, {})["train_loss"] = float(m.group(3))
        out["lincls"][epoch]["train_acc"] = float(m.group(4))
    for m in LINCLS_VAL_RE.finditer(text):
        epoch = int(m.group(1))
        out["lincls"].setdefault(epoch, {})["val_loss"] = float(m.group(3))
        out["lincls"][epoch]["val_acc"] = float(m.group(4))
        out["lincls"][epoch]["val_macroF"] = float(m.group(5))

    fm = FINAL_RE.search(text)
    if fm:
        out["final"] = {
            "test_loss": float(fm.group(1)),
            "test_acc": float(fm.group(2)),
            "miF": float(fm.group(3)),
            "weighted_F1": float(fm.group(4)),
            "macro_F1": float(fm.group(5)),
        }
    return out


def _fmt(v: float | None) -> str:
    if v is None:
        return "-"
    return f"{v:.4f}"


def _delta(a: float | None, b: float | None) -> str:
    # b - a
    if a is None or b is None:
        return "-"
    return f"{(b - a):+.4f}"


def build_markdown(simclr_path: Path, augpred_path: Path, sim: dict, aug: dict) -> str:
    lines: list[str] = []
    lines.append("# Epoch-wise SSL Comparison (SResNet1D)")
    lines.append("")
    lines.append(f"- SimCLR log: `{simclr_path}`")
    lines.append(f"- AugPred log: `{augpred_path}`")
    lines.append("")

    lines.append("## Final Test Metrics")
    lines.append("")
    lines.append("| Metric | SimCLR | AugPred | Delta (AugPred - SimCLR) |")
    lines.append("|---|---:|---:|---:|")
    final_metrics = ("test_loss", "test_acc", "miF", "weighted_F1", "macro_F1")
    for metric in final_metrics:
        s = sim["final"][metric] if sim["final"] else None
        a = aug["final"][metric] if aug["final"] else None
        lines.append(f"| {metric} | {_fmt(s)} | {_fmt(a)} | {_delta(s, a)} |")
    lines.append("")

    lines.append("## Pretrain Epoch-wise")
    lines.append("")
    lines.append("| Epoch | SimCLR train_loss | AugPred train_loss | Delta | SimCLR val_loss | AugPred val_loss | Delta |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    pretrain_epochs = sorted(set(sim["pretrain"].keys()) | set(aug["pretrain"].keys()))
    for e in pretrain_epochs:
        s = sim["pretrain"].get(e, {})
        a = aug["pretrain"].get(e, {})
        st = s.get("train_loss")
        at = a.get("train_loss")
        sv = s.get("val_loss")
        av = a.get("val_loss")
        lines.append(
            f"| {e} | {_fmt(st)} | {_fmt(at)} | {_delta(st, at)} | {_fmt(sv)} | {_fmt(av)} | {_delta(sv, av)} |"
        )
    lines.append("")

    lines.append("## Linear-Eval Epoch-wise")
    lines.append("")
    lines.append("| Epoch | SimCLR train_loss | AugPred train_loss | Delta | SimCLR train_acc | AugPred train_acc | Delta | SimCLR val_loss | AugPred val_loss | Delta | SimCLR val_acc | AugPred val_acc | Delta | SimCLR val_macroF | AugPred val_macroF | Delta |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    lincls_epochs = sorted(set(sim["lincls"].keys()) | set(aug["lincls"].keys()))
    for e in lincls_epochs:
        s = sim["lincls"].get(e, {})
        a = aug["lincls"].get(e, {})
        lines.append(
            f"| {e} | "
            f"{_fmt(s.get('train_loss'))} | {_fmt(a.get('train_loss'))} | {_delta(s.get('train_loss'), a.get('train_loss'))} | "
            f"{_fmt(s.get('train_acc'))} | {_fmt(a.get('train_acc'))} | {_delta(s.get('train_acc'), a.get('train_acc'))} | "
            f"{_fmt(s.get('val_loss'))} | {_fmt(a.get('val_loss'))} | {_delta(s.get('val_loss'), a.get('val_loss'))} | "
            f"{_fmt(s.get('val_acc'))} | {_fmt(a.get('val_acc'))} | {_delta(s.get('val_acc'), a.get('val_acc'))} | "
            f"{_fmt(s.get('val_macroF'))} | {_fmt(a.get('val_macroF'))} | {_delta(s.get('val_macroF'), a.get('val_macroF'))} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build epoch-wise SimCLR vs AugPred markdown comparison from two slurm logs."
    )
    ap.add_argument("--simclr_log", required=True, help="Path to SimCLR slurm .out log")
    ap.add_argument("--augpred_log", required=True, help="Path to AugPred slurm .out log")
    ap.add_argument(
        "--out_md",
        default="",
        help="Optional output markdown path; if omitted, markdown is printed to stdout",
    )
    args = ap.parse_args()

    simclr_path = Path(args.simclr_log)
    augpred_path = Path(args.augpred_log)
    if not simclr_path.exists():
        raise FileNotFoundError(f"SimCLR log not found: {simclr_path}")
    if not augpred_path.exists():
        raise FileNotFoundError(f"AugPred log not found: {augpred_path}")

    sim = _parse_log(simclr_path)
    aug = _parse_log(augpred_path)
    md = build_markdown(simclr_path, augpred_path, sim, aug)

    if args.out_md:
        out_path = Path(args.out_md)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(md, encoding="utf-8")
        print(f"Wrote comparison markdown to: {out_path}")
    else:
        print(md)


if __name__ == "__main__":
    main()
