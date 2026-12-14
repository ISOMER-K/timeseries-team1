"""Add deterministic settings-only hashes to saved E3-E5 fit artifacts."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
sys.path.insert(0, str(ROOT / "src"))
from config_fingerprint import fit_configuration_hash


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or ()), list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    summary = {}
    for stage in ("e3", "e4", "e5"):
        fit_path = REPORTS / f"{stage}_fit_log.csv"
        fields, fit_rows = read_csv(fit_path)
        if "fit_config_hash" not in fields:
            fields.append("fit_config_hash")
        hashes = {}
        for row in fit_rows:
            try:
                config = json.loads(row.get("config_json") or "{}")
                row["fit_config_hash"] = fit_configuration_hash(config)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise RuntimeError(f"Cannot compute fit_config_hash for {stage} fit row.") from exc
            key = (row["model_id"], row["input_code"], row["target"])
            hashes[key] = row["fit_config_hash"]
        write_csv(fit_path, fields, fit_rows)

        artifact_counts = {}
        for suffix in ("metrics.csv", "training_loss.csv"):
            path = REPORTS / f"{stage}_{suffix}"
            metric_fields, metric_rows = read_csv(path)
            if "fit_config_hash" not in metric_fields:
                metric_fields.append("fit_config_hash")
            missing = []
            for row in metric_rows:
                key = (row["model_id"], row["input_code"], row["target"])
                row["fit_config_hash"] = hashes.get(key, "")
                if not row["fit_config_hash"]:
                    missing.append(key)
            if missing:
                raise RuntimeError(f"Missing fit-log hashes for {stage} {suffix}: {missing[:5]}")
            write_csv(path, metric_fields, metric_rows)
            artifact_counts[suffix] = len(metric_rows)

        summary_path = REPORTS / f"{stage}_summary.json"
        stage_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        stage_summary["config_hash_semantics"] = (
            "config_hash is the serialized fitted-run fingerprint and may include measured loss values; "
            "fit_config_hash is the deterministic canonical settings/input-contract hash excluding measured losses."
        )
        summary_path.write_text(json.dumps(stage_summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary[stage] = {"fit_rows": len(fit_rows), "metrics_hash_rows": artifact_counts["metrics.csv"],
                          "training_loss_hash_rows": artifact_counts["training_loss.csv"],
                          "distinct_fit_conditions": len(hashes), "stable_hash_fields_added": True}

    amendment_path = REPORTS / "e3_repair_amendment.json"
    amendment = json.loads(amendment_path.read_text(encoding="utf-8"))
    amendment["fit_configuration_hash_backfill"] = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE",
        "semantics": "config_hash retained as the legacy result-sensitive run fingerprint; fit_config_hash excludes measured loss outcomes and covers fixed settings plus input/preprocessing contract.",
        "stage_counts": summary,
    }
    amendment["replay"]["artifact_sha256_after_hash_backfill"] = {
        f"{stage}_{suffix}": __import__("hashlib").sha256((REPORTS / f"{stage}_{suffix}").read_bytes()).hexdigest()
        for stage in ("e3", "e4", "e5")
        for suffix in ("metrics.csv", "fit_log.csv", "training_loss.csv", "summary.json")
    }
    amendment_path.write_text(json.dumps(amendment, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
