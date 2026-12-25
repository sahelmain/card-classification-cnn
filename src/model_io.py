"""Save training outputs relative to the project root."""

from pathlib import Path


def save_model(model, filename):
    path = Path("results") / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(path))
    return path
