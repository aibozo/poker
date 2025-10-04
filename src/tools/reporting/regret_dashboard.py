"""Generate iteration-level regret/policy summaries from training events."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Dict, Iterable, List


@dataclass(slots=True)
class IterationMetrics:
    iteration: int
    mean_total_loss: float | None = None
    mean_abs_residual: float | None = None
    mean_target_regret: float | None = None
    predicted_policy_entropy: float | None = None
    target_policy_entropy: float | None = None
    mean_advantage_loss: float | None = None
    mean_value_loss: float | None = None
    mean_adv_gradient_norm: float | None = None
    mean_value_gradient_norm: float | None = None
    mean_preprocess_ms: float | None = None
    mean_forward_ms: float | None = None
    mean_backward_ms: float | None = None
    mean_optimizer_ms: float | None = None
    mean_max_cuda_memory_mb: float | None = None
    curriculum_gate: float | None = None
    gate_max_regret: float | None = None
    gate_min_entropy: float | None = None
    street_bucket_counts: Dict[str, int] | None = None
    street_mix_counts: Dict[str, int] | None = None

    def as_row(self) -> Dict[str, float | int | None]:
        payload: Dict[str, float | int | None] = {
            "iteration": self.iteration,
            "mean_total_loss": self.mean_total_loss,
            "mean_abs_residual": self.mean_abs_residual,
            "mean_target_regret": self.mean_target_regret,
            "predicted_policy_entropy": self.predicted_policy_entropy,
            "target_policy_entropy": self.target_policy_entropy,
            "mean_advantage_loss": self.mean_advantage_loss,
            "mean_value_loss": self.mean_value_loss,
            "mean_adv_gradient_norm": self.mean_adv_gradient_norm,
            "mean_value_gradient_norm": self.mean_value_gradient_norm,
            "mean_preprocess_ms": self.mean_preprocess_ms,
            "mean_forward_ms": self.mean_forward_ms,
            "mean_backward_ms": self.mean_backward_ms,
            "mean_optimizer_ms": self.mean_optimizer_ms,
            "mean_max_cuda_memory_mb": self.mean_max_cuda_memory_mb,
            "curriculum_gate": self.curriculum_gate,
            "gate_max_regret": self.gate_max_regret,
            "gate_min_entropy": self.gate_min_entropy,
        }
        if self.street_bucket_counts is not None:
            for street, count in sorted(self.street_bucket_counts.items()):
                payload[f"street_bucket_{street}"] = count
        if self.street_mix_counts is not None:
            for street, count in sorted(self.street_mix_counts.items()):
                payload[f"street_mix_{street}"] = count
        for street, util in self.street_utilization().items():
            payload[f"street_util_{street}"] = util
        return payload

    def gate_status(self) -> str:
        if self.curriculum_gate is None:
            return "unknown"
        return "pass" if self.curriculum_gate >= 0.5 else "fail"

    def street_utilization(self) -> Dict[str, float]:
        if not self.street_bucket_counts:
            return {}
        util: Dict[str, float] = {}
        for street, bucket_count in self.street_bucket_counts.items():
            if bucket_count <= 0:
                continue
            mix = 0
            if self.street_mix_counts and street in self.street_mix_counts:
                mix = self.street_mix_counts[street]
            ratio = min(float(mix) / float(bucket_count), 1.0) if mix else 0.0
            util[street] = ratio
        return util

    def bucket_util_status(self, threshold: float = 0.25) -> str:
        util = self.street_utilization()
        if not util:
            return "n/a"
        if any(value < threshold for value in util.values()):
            return "low"
        return "ok"


def _load_events(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _collect_metrics(events: Iterable[dict]) -> List[IterationMetrics]:
    by_iteration: Dict[int, IterationMetrics] = {}
    for event in events:
        component = event.get("component")
        if component not in {"trainer", "evaluation"}:
            continue
        metric = event.get("metric")
        tags = event.get("tags", {})
        iteration_tag = tags.get("iteration")
        if iteration_tag is None:
            if component != "evaluation" or metric != "exploitability":
                continue
            iteration = -1
        else:
            try:
                iteration = int(iteration_tag)
            except (TypeError, ValueError):
                continue
        bucket = by_iteration.setdefault(iteration, IterationMetrics(iteration=iteration))
        value = float(event.get("value", 0.0))
        if component == "evaluation" and metric == "exploitability":
            if "street_bucket_counts" in tags:
                payload = tags["street_bucket_counts"]
                if isinstance(payload, str):
                    try:
                        payload = json.loads(payload)
                    except json.JSONDecodeError:
                        payload = None
                if isinstance(payload, dict):
                    try:
                        bucket.street_bucket_counts = {str(k): int(v) for k, v in payload.items()}
                    except (TypeError, ValueError):
                        bucket.street_bucket_counts = None
            if "street_mix" in tags:
                mix_payload = tags["street_mix"]
                if isinstance(mix_payload, str):
                    try:
                        mix_payload = json.loads(mix_payload)
                    except json.JSONDecodeError:
                        mix_payload = None
                if isinstance(mix_payload, dict):
                    try:
                        bucket.street_mix_counts = {str(k): int(v) for k, v in mix_payload.items()}
                    except (TypeError, ValueError):
                        bucket.street_mix_counts = None
            continue
        if metric == "iteration_loss":
            bucket.mean_total_loss = value
        elif metric == "mean_abs_residual":
            bucket.mean_abs_residual = value
        elif metric == "mean_target_regret":
            bucket.mean_target_regret = value
        elif metric == "predicted_policy_entropy":
            bucket.predicted_policy_entropy = value
        elif metric == "target_policy_entropy":
            bucket.target_policy_entropy = value
        elif metric == "mean_advantage_loss":
            bucket.mean_advantage_loss = value
        elif metric == "mean_value_loss":
            bucket.mean_value_loss = value
        elif metric == "mean_adv_gradient_norm":
            bucket.mean_adv_gradient_norm = value
        elif metric == "mean_value_gradient_norm":
            bucket.mean_value_gradient_norm = value
        elif metric == "mean_preprocess_ms":
            bucket.mean_preprocess_ms = value
        elif metric == "mean_forward_ms":
            bucket.mean_forward_ms = value
        elif metric == "mean_backward_ms":
            bucket.mean_backward_ms = value
        elif metric == "mean_optimizer_ms":
            bucket.mean_optimizer_ms = value
        elif metric == "mean_max_cuda_memory_mb":
            bucket.mean_max_cuda_memory_mb = value
        elif metric == "curriculum_gate":
            bucket.curriculum_gate = value
            if "max_mean_abs_regret" in tags:
                try:
                    bucket.gate_max_regret = float(tags["max_mean_abs_regret"])
                except (TypeError, ValueError):
                    bucket.gate_max_regret = None
            if "min_policy_entropy" in tags:
                try:
                    bucket.gate_min_entropy = float(tags["min_policy_entropy"])
                except (TypeError, ValueError):
                    bucket.gate_min_entropy = None
    return [by_iteration[idx] for idx in sorted(by_iteration)]


def _write_csv(rows: List[IterationMetrics], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "iteration",
        "mean_total_loss",
        "mean_abs_residual",
        "mean_target_regret",
        "predicted_policy_entropy",
        "target_policy_entropy",
        "mean_advantage_loss",
        "mean_value_loss",
        "mean_adv_gradient_norm",
        "mean_value_gradient_norm",
        "mean_preprocess_ms",
        "mean_forward_ms",
        "mean_backward_ms",
        "mean_optimizer_ms",
        "mean_max_cuda_memory_mb",
        "curriculum_gate",
        "gate_max_regret",
        "gate_min_entropy",
        "gate_status",
        "bucket_util_status",
    ]
    bucket_fields = sorted(
        {
            key
            for row in rows
            if row.street_bucket_counts
            for key in (f"street_bucket_{street}" for street in row.street_bucket_counts)
        }
    )
    fieldnames.extend(bucket_fields)
    mix_fields = sorted(
        {
            key
            for row in rows
            if row.street_mix_counts
            for key in (f"street_mix_{street}" for street in row.street_mix_counts)
        }
    )
    util_fields = sorted(
        {
            key
            for row in rows
            if row.street_bucket_counts
            for key in (f"street_util_{street}" for street in row.street_bucket_counts)
        }
    )
    fieldnames.extend(mix_fields)
    fieldnames.extend(util_fields)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            payload = row.as_row()
            payload["gate_status"] = row.gate_status()
            util_status = row.bucket_util_status()
            payload["bucket_util_status"] = util_status
            if bucket_fields:
                for bucket_field in bucket_fields:
                    payload.setdefault(bucket_field, None)
            if mix_fields:
                for mix_field in mix_fields:
                    payload.setdefault(mix_field, None)
            if util_fields:
                for util_field in util_fields:
                    payload.setdefault(util_field, None)
            writer.writerow(payload)


def _write_markdown(rows: List[IterationMetrics], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        (
            "| Iteration | Mean Loss | Residual | Target Regret | Pred. Entropy | "
            "Target Entropy | Adv Loss | Val Loss | Adv Grad | Val Grad | "
            "Pre ms | Fwd ms | Bwd ms | Opt ms | Max CUDA MB | Gate | "
            "Bucket Util | Buckets |"
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        bucket_text = ""
        if row.street_bucket_counts:
            parts = [
                f"{street}:{count}" for street, count in sorted(row.street_bucket_counts.items())
            ]
            bucket_text = "<br>".join(parts)
        util_text = ""
        util_map = row.street_utilization()
        if util_map:
            util_parts = [f"{street}:{util:.2f}" for street, util in sorted(util_map.items())]
            util_text = "<br>".join(util_parts)
        lines.append(
            (
                "| {iteration} | {loss:.3f} | {resid:.3f} | {target:.3f} | "
                "{pred_ent:.3f} | {tgt_ent:.3f} | {adv_loss:.3f} | {val_loss:.3f} | "
                "{adv_grad:.3f} | {val_grad:.3f} | {pre_ms:.2f} | {fwd_ms:.2f} | "
                "{bwd_ms:.2f} | {opt_ms:.2f} | {cuda_mb:.1f} | {status} | "
                "{util_status} | {buckets} |"
            ).format(
                iteration=row.iteration,
                loss=row.mean_total_loss or 0.0,
                resid=row.mean_abs_residual or 0.0,
                target=row.mean_target_regret or 0.0,
                pred_ent=row.predicted_policy_entropy or 0.0,
                tgt_ent=row.target_policy_entropy or 0.0,
                adv_loss=row.mean_advantage_loss or 0.0,
                val_loss=row.mean_value_loss or 0.0,
                adv_grad=row.mean_adv_gradient_norm or 0.0,
                val_grad=row.mean_value_gradient_norm or 0.0,
                pre_ms=row.mean_preprocess_ms or 0.0,
                fwd_ms=row.mean_forward_ms or 0.0,
                bwd_ms=row.mean_backward_ms or 0.0,
                opt_ms=row.mean_optimizer_ms or 0.0,
                cuda_mb=row.mean_max_cuda_memory_mb or 0.0,
                status=row.gate_status()
                + (
                    ";" + row.bucket_util_status()
                    if row.bucket_util_status() not in {"n/a", "ok"}
                    else ""
                ),
                util_status=util_text,
                buckets=bucket_text,
            )
        )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_summary(rows: List[IterationMetrics], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_lines = [
        "# Curriculum Dashboard Summary",
        "",
    ]
    latest = rows[-1]
    summary_lines.append(f"Latest iteration: {latest.iteration}")
    if latest.street_bucket_counts:
        summary_lines.append("Street bucket counts:")
        for street, count in sorted(latest.street_bucket_counts.items()):
            summary_lines.append(f"- {street}: {count}")
    util_map = latest.street_utilization()
    if util_map:
        summary_lines.append("Street utilization (mix/buckets capped @1.0):")
        for street, util in sorted(util_map.items()):
            summary_lines.append(f"- {street}: {util:.2f}")
        summary_lines.append(f"Utilization status: {latest.bucket_util_status()}")
    summary_lines.append("")
    summary_lines.append(f"Gate status: {latest.gate_status()}")
    summary_lines.append(f"Bucket utilization status: {latest.bucket_util_status()}")
    output.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def _emit_events(rows: List[IterationMetrics], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).isoformat(timespec="seconds")
    with target.open("a", encoding="utf-8") as handle:
        for row in rows:
            iteration_tag = str(row.iteration)
            for metric_name, value in (
                ("mean_abs_residual", row.mean_abs_residual or 0.0),
                ("mean_target_regret", row.mean_target_regret or 0.0),
                ("predicted_policy_entropy", row.predicted_policy_entropy or 0.0),
                ("target_policy_entropy", row.target_policy_entropy or 0.0),
                ("mean_advantage_loss", row.mean_advantage_loss or 0.0),
                ("mean_value_loss", row.mean_value_loss or 0.0),
                ("mean_adv_gradient_norm", row.mean_adv_gradient_norm or 0.0),
                ("mean_value_gradient_norm", row.mean_value_gradient_norm or 0.0),
                ("mean_preprocess_ms", row.mean_preprocess_ms or 0.0),
                ("mean_forward_ms", row.mean_forward_ms or 0.0),
                ("mean_backward_ms", row.mean_backward_ms or 0.0),
                ("mean_optimizer_ms", row.mean_optimizer_ms or 0.0),
                ("mean_max_cuda_memory_mb", row.mean_max_cuda_memory_mb or 0.0),
                ("curriculum_gate", row.curriculum_gate or 0.0),
            ):
                event = {
                    "timestamp": timestamp,
                    "component": "curriculum_dashboard",
                    "metric": metric_name,
                    "value": float(value),
                    "tags": {
                        "iteration": iteration_tag,
                        "gate_status": row.gate_status(),
                    },
                }
                handle.write(json.dumps(event) + "\n")


def build_dashboard(
    events_path: Path,
    output_dir: Path,
    *,
    events_out: Path | None = None,
) -> None:
    metrics = _collect_metrics(_load_events(events_path))
    if not metrics:
        raise SystemExit("no trainer metrics found in events stream")
    _write_csv(metrics, output_dir / "regret_metrics.csv")
    _write_markdown(metrics, output_dir / "regret_summary.md")
    _write_summary(metrics, output_dir / "regret_overview.md")
    if events_out is not None:
        _emit_events(metrics, events_out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render regret/policy metrics from events JSONL logs"
    )
    parser.add_argument("events", type=Path, help="Path to events.jsonl")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("."),
        help="Directory to place the dashboard artifacts (defaults to events directory)",
    )
    parser.add_argument(
        "--emit-events",
        action="store_true",
        help="Append aggregated metrics to a JSONL stream for live monitoring",
    )
    parser.add_argument(
        "--events-path",
        type=Path,
        default=None,
        help="Explicit path for emitted events (defaults to <out>/curriculum_events.jsonl)",
    )
    args = parser.parse_args()
    output_dir = args.out if args.out != Path(".") else args.events.parent
    events_out = None
    if args.emit_events:
        events_out = args.events_path or (output_dir / "curriculum_events.jsonl")
    build_dashboard(args.events, output_dir, events_out=events_out)


if __name__ == "__main__":  # pragma: no cover
    main()
