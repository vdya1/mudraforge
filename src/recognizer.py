"""
Gesture recognition and prediction smoothing module.
Loads the trained scikit-learn artifact and stabilizes predictions across frames.
"""
from __future__ import annotations

import logging
from collections import Counter, deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np

from src.features import FEATURE_DIM
from src.settings import PROJECT_ROOT, Settings

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH: Path = PROJECT_ROOT / "models" / "best_model.joblib"


class PredictionSmoother:
    """
    Smooths sequential (label, confidence) predictions across a sliding window.

    Accepts a label only when it appears at least `min_votes` times in the last
    `window_size` frames with average confidence >= `min_confidence`.
    Clears the buffer after `no_hand_clear_frames` consecutive frames without a hand.
    """

    def __init__(
        self,
        window_size: int = 7,
        min_votes: int = 5,
        min_confidence: float = 0.70,
        no_hand_clear_frames: int = 10,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1.")
        if not (1 <= min_votes <= window_size):
            raise ValueError("min_votes must be between 1 and window_size.")
        if not (0.0 <= min_confidence <= 1.0):
            raise ValueError("min_confidence must be in [0.0, 1.0].")
        if no_hand_clear_frames < 1:
            raise ValueError("no_hand_clear_frames must be at least 1.")

        self.window_size = window_size
        self.min_votes = min_votes
        self.min_confidence = min_confidence
        self.no_hand_clear_frames = no_hand_clear_frames
        self.buffer: Deque[Tuple[str, float]] = deque(maxlen=window_size)
        self.no_hand_frames: int = 0

    @classmethod
    def from_settings(cls, settings: Settings) -> PredictionSmoother:
        """Construct a PredictionSmoother configured from Settings."""
        return cls(
            window_size=settings.smoothing_window,
            min_votes=settings.min_votes,
            min_confidence=settings.min_confidence,
            no_hand_clear_frames=settings.no_hand_clear_frames,
        )

    def clear(self) -> None:
        """Reset smoothing buffer and missing-hand counter."""
        self.buffer.clear()
        self.no_hand_frames = 0

    def update(
        self, prediction: Optional[Tuple[str, float]]
    ) -> Optional[Tuple[str, float]]:
        """
        Add a frame prediction `(label, confidence)` or `None` when no hand is detected.

        Returns `(accepted_label, avg_confidence)` or `None` if consensus is not reached.
        """
        if prediction is None:
            self.no_hand_frames += 1
            if self.no_hand_frames >= self.no_hand_clear_frames:
                self.buffer.clear()
            return None

        label, confidence = prediction
        self.no_hand_frames = 0
        self.buffer.append((str(label), float(confidence)))

        counts = Counter(lbl for lbl, _ in self.buffer)
        top_label, top_count = counts.most_common(1)[0]
        if top_count < self.min_votes:
            return None

        matching_confs = [conf for lbl, conf in self.buffer if lbl == top_label]
        avg_conf = float(sum(matching_confs) / len(matching_confs))
        if avg_conf < self.min_confidence:
            return None

        return top_label, avg_conf

    def smooth(self, prediction: str, confidence: float = 1.0) -> Optional[str]:
        """Convenience wrapper returning only the accepted label or None."""
        result = self.update((prediction, confidence))
        return result[0] if result is not None else None


class GestureRecognizer:
    """Classifies 63-D feature vectors using the trained best_model.joblib artifact."""

    def __init__(self, model_path: Optional[Path | str] = None) -> None:
        self.model_path: Path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        self._artifact: Optional[Dict[str, Any]] = None
        self.load()

    def load(self) -> None:
        """Load the serialized model artifact from disk."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"No trained model found at {self.model_path}. "
                "Record gestures ('python scripts/record_gestures.py --all-defaults --sessions 3') "
                "and train a model ('python scripts/train_models.py') first."
            )
        loaded = joblib.load(self.model_path)
        if not isinstance(loaded, dict) or "pipeline" not in loaded:
            raise ValueError(
                f"Model file {self.model_path} has an invalid format. "
                "Retrain with 'python scripts/train_models.py'."
            )
        self._artifact = loaded
        logger.info(
            "Loaded %s model from %s (labels=%s).",
            loaded.get("model_name", "unknown"),
            self.model_path,
            loaded.get("labels", []),
        )

    @property
    def model_name(self) -> str:
        """Return the winning estimator's name."""
        assert self._artifact is not None
        return str(self._artifact.get("model_name", "unknown"))

    @property
    def labels(self) -> List[str]:
        """Return the sorted list of gesture labels known by the model."""
        assert self._artifact is not None
        return [str(lbl) for lbl in self._artifact.get("labels", [])]

    @property
    def metadata(self) -> Dict[str, Any]:
        """Return model metadata excluding the sklearn pipeline."""
        assert self._artifact is not None
        return {k: v for k, v in self._artifact.items() if k != "pipeline"}

    def predict(
        self, feature_vector: Sequence[float] | np.ndarray
    ) -> Tuple[str, float]:
        """Predict `(gesture_label, confidence)` for a single 63-D feature vector."""
        if self._artifact is None:
            raise RuntimeError("Model is not loaded.")

        vec = np.asarray(feature_vector, dtype=np.float32).reshape(-1)
        if vec.shape != (FEATURE_DIM,):
            raise ValueError(
                f"Expected {FEATURE_DIM}-D feature vector, got length {vec.shape[0]}."
            )

        pipeline = self._artifact["pipeline"]
        X = vec.reshape(1, FEATURE_DIM)

        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(X)[0]
            classes = pipeline.classes_
            best_idx = int(np.argmax(probs))
            return str(classes[best_idx]), float(probs[best_idx])

        pred = pipeline.predict(X)[0]
        return str(pred), 1.0
