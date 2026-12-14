"""Small file helpers shared by the server entry points."""

import json
from pathlib import Path


def save_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def effective_steps(sequence, maximum=None):
    return min(len(sequence) - 1, maximum) if maximum is not None else len(sequence) - 1
