"""Load and combine the existing ISL camera classifiers."""
import sys
import threading
from pathlib import Path

# Handoff mapping bug: these map to a different person's sign. Treated as "no sign" until Member 2 fixes/confirms them.
BLOCKED_WORDS = {"mother", "mom", "sister"}


class IslAdapter:
    def __init__(self, isl_dir: Path, predictor=None, map_fn=None):
        self.isl_dir, self._predictor, self._map_fn = Path(isl_dir), predictor, map_fn
        # The checkpoints use different feature extractors and label sets.
        # Keep their predictors separate and combine their per-window results.
        self._predictors = [("isl_classifier_55", predictor)] if predictor is not None else []
        self._lock = threading.Lock()  # MediaPipe is not thread-safe, so predictions run one at a time
        self.reasons: dict[str, str] = {}

    @property
    def can_predict(self) -> bool:
        return bool(self._predictors) and all(hasattr(p, "predict_frames") for _, p in self._predictors)

    @property
    def can_map_text(self) -> bool:
        return self._map_fn is not None

    def load(self) -> None:
        """Load both camera checkpoints once at startup; retain any model-specific errors."""
        d = self.isl_dir
        if not (d / "isl_preprocess.py").exists():
            self.reasons["isl"] = f"Member 2's files not found in {d}"
            return
        sys.path.insert(0, str(d))
        try:
            import isl_preprocess
        except Exception as e:
            self.reasons["isl"] = f"Could not import isl_preprocess: {e}"
            return
        self._map_fn = isl_preprocess.map_text_to_isl

        errors = []
        legacy_needed = [
            "isl_model.pth", "label_mapping.json", "isl_vocabulary.json",
            "models/hand_landmarker.task", "models/pose_landmarker.task",
        ]
        legacy_missing = [name for name in legacy_needed if not (d / name).exists()]
        if legacy_missing:
            errors.append(f"55-class model missing files: {', '.join(legacy_missing)}")
        else:
            try:
                legacy = isl_preprocess.ISLPredictor(
                    model_path=str(d / "isl_model.pth"),
                    label_mapping_path=str(d / "label_mapping.json"),
                    models_dir=str(d / "models"),
                )
                self._predictors.append(("isl_classifier_55", legacy))
            except Exception as e:
                errors.append(f"55-class model could not start: {e}")

        checkpoint = d / "isl_12class_seasons_electronics.pt"
        if checkpoint.is_file():
            try:
                from isl_12class import ISL12Predictor
                newer = ISL12Predictor(
                    checkpoint_path=checkpoint,
                    holistic_model_path=d / "models" / "holistic_landmarker.task",
                )
                self._predictors.append(("isl_include12_seasons_electronics", newer))
            except Exception as e:
                errors.append(f"12-class model could not start: {e}")
        else:
            errors.append(f"12-class checkpoint not found: {checkpoint}")

        if errors:
            self.reasons["sign_models_partial"] = "; ".join(errors)
        else:
            self.reasons.pop("sign_models_partial", None)
        if not self._predictors:
            self.reasons["sign_predict"] = self.reasons.get("sign_models_partial", "No ISL camera model could be loaded.")
        else:
            self.reasons.pop("sign_predict", None)

    def predict(self, frames_bgr, timestamp: float) -> dict:
        with self._lock:
            results = []
            for model_name, predictor in self._predictors:
                result = predictor.predict_frames(frames_bgr, timestamp)
                results.append((model_name, predictor, result))

            confident = [
                (name, predictor, result)
                for name, predictor, result in results
                if result.get("label") != "uncertain"
                and float(result.get("confidence", 0.0)) >= float(getattr(predictor, "threshold", 0.60))
            ]
            if confident:
                # The two vocabularies are disjoint; select the strongest accepted
                # result using margin above that model's own confidence threshold.
                model_name, _, selected = max(
                    confident,
                    key=lambda item: (
                        float(item[2].get("confidence", 0.0)) - float(getattr(item[1], "threshold", 0.60)),
                        float(item[2].get("confidence", 0.0)),
                    ),
                )
                return {**selected, "model": model_name, "timestamp": timestamp}

            model_name, _, selected = max(results, key=lambda item: float(item[2].get("confidence", 0.0)))
            return {**selected, "model": model_name, "label": "uncertain", "timestamp": timestamp}

    def map_text(self, text: str) -> dict:
        raw = self._map_fn(text)
        mapping = []
        for m in raw["mapping"]:
            if m["word"] in BLOCKED_WORDS:
                m = {**m, "sign_available": False, "asset": None, "fallback": "fingerspell"}
            mapping.append(m)
        return {"mapping": mapping, "emergency_suggested": bool(raw.get("emergency")), "matched_emergency_word": raw.get("matched_emergency_word")}
