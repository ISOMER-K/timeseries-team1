"""Read and validate the compact model-state portion of the YAML registry."""

from pathlib import Path
import re

ALLOWED_STATUSES = {
    "DONE", "FAILED", "BLOCKED_MISSING_DATA", "BLOCKED_DEPENDENCY", "SKIPPED_BY_PREDEFINED_RULE"
}
EXPECTED_MODEL_IDS = {"B0", "B1", "B2", "B3"}
EXPECTED_MODEL_IDS.update(f"T{i:02d}" for i in range(1, 15))
EXPECTED_MODEL_IDS.update(f"Q{i:02d}" for i in range(1, 12))


def load_registry(path):
    """Read only model IDs and run-state fields, without requiring PyYAML."""
    text = Path(path).read_text(encoding="utf-8")
    model_section = re.search(r"(?m)^models:\s*$", text)
    if not model_section:
        raise ValueError("registry has no models section")
    lines = text[model_section.end():].splitlines()
    starts = [i for i, line in enumerate(lines) if re.match(r"^- id:\s*\S+", line)]
    models = []
    for position, start in enumerate(starts):
        end = starts[position + 1] if position + 1 < len(starts) else len(lines)
        block = lines[start:end]
        model_id = re.match(r"^- id:\s*(\S+)", block[0]).group(1)
        entry = {"id": model_id}
        for key in ("name", "family", "priority", "status", "status_reason", "attempt_count"):
            match = next((re.match(rf"^  {key}:\s*(.*)$", line) for line in block if re.match(rf"^  {key}:", line)), None)
            if match:
                raw = match.group(1).strip()
                if key == "attempt_count":
                    entry[key] = int(raw)
                elif raw == "null":
                    entry[key] = None
                elif raw.startswith('"') and raw.endswith('"'):
                    entry[key] = raw[1:-1]
                else:
                    entry[key] = raw
        models.append(entry)
    return {"models": models}


def validate_registry(registry):
    models = registry.get("models", [])
    ids = [model.get("id") for model in models]
    if len(ids) != 29 or set(ids) != EXPECTED_MODEL_IDS or len(set(ids)) != 29:
        raise ValueError("model registry must contain each of the 29 required IDs exactly once")
    for model in models:
        status = model.get("status")
        reason = model.get("status_reason")
        if status not in ALLOWED_STATUSES:
            raise ValueError(f"{model['id']} has invalid final status: {status!r}")
        if not reason:
            raise ValueError(f"{model['id']} needs a status_reason")
    return {
        "model_count": len(models),
        "blocked_count": sum(m["status"].startswith("BLOCKED") for m in models),
        "attempt_count": sum(m.get("attempt_count", 0) for m in models),
    }
