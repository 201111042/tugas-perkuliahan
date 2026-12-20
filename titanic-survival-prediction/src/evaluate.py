"""Utilitas evaluasi artifact model tersimpan."""
from pathlib import Path
import joblib


def load_artifact(path: str | Path | None = None) -> dict:
    model_path = Path(path) if path else Path(__file__).resolve().parents[1] / "models" / "model.joblib"
    return joblib.load(model_path)
