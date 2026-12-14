
import csv
import os
from functools import lru_cache

import numpy as np
import soundfile as sf
import tensorflow as tf
import tensorflow_hub as hub

from scipy.signal import resample_poly


YAMNET_MODEL_URL = "https://tfhub.dev/google/yamnet/1"
TARGET_SAMPLE_RATE = 16000


@lru_cache(maxsize=1)
def load_yamnet_model():
    """Load and cache the pretrained YAMNet model."""
    print("Loading YAMNet model...")

    model = hub.load(YAMNET_MODEL_URL)

    print("YAMNet model loaded successfully!")
    return model


@lru_cache(maxsize=1)
def load_class_names():
    """Load the 521 sound-class names provided by YAMNet."""
    model = load_yamnet_model()

    class_map_path = model.class_map_path().numpy().decode("utf-8")

    with tf.io.gfile.GFile(class_map_path, "r") as file:
        reader = csv.DictReader(file)
        class_names = {
            int(row["index"]): row["display_name"]
            for row in reader
        }

    return class_names


def load_audio(audio_path):
    """Read audio, convert to mono, and resample to 16 kHz."""

    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    waveform, sample_rate = sf.read(audio_path, dtype="float32")

    if waveform.size == 0:
        raise ValueError("Audio file is empty.")

    # Convert stereo or multichannel audio to mono.
    if waveform.ndim == 2:
        waveform = np.mean(waveform, axis=1)

    # Resample audio to 16 kHz if necessary.
    if sample_rate != TARGET_SAMPLE_RATE:
        waveform = resample_poly(
            waveform,
            TARGET_SAMPLE_RATE,
            sample_rate
        ).astype(np.float32)

    # Ensure the waveform is a one-dimensional float32 array.
    waveform = np.asarray(waveform, dtype=np.float32)

    return waveform



def detect_environmental_sounds(
    audio_path,
    top_k=3,
    min_confidence=0.0
):
    """
    Detect environmental sounds in individual YAMNet audio patches.
    Returns timestamped predictions for each patch.
    """

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between 0 and 1.")

    model = load_yamnet_model()
    class_names = load_class_names()

    waveform = load_audio(audio_path)
    duration = len(waveform) / TARGET_SAMPLE_RATE

    # YAMNet returns one score vector per audio patch.
    scores, embeddings, spectrogram = model(waveform)

    scores = scores.numpy()
    diagnostic_terms = ("alarm", "knock", "door", "bell")

    diagnostic_indices = [
    (int(index), label)
    for index, label in class_names.items()
    if any(
        term in str(label).lower()
        for term in diagnostic_terms
    )
]

    patch_duration = 0.96
    patch_hop = 0.48

    segments = []

    for i, patch_scores in enumerate(scores):

        start_time = i * patch_hop
        end_time = min(start_time + patch_duration, duration)

        top_indices = np.argsort(patch_scores)[::-1][:top_k]

        predictions = []

        for index in top_indices:

            confidence = float(patch_scores[index])

            if confidence >= min_confidence:
                predictions.append({
                    "sound": class_names[int(index)],
                    "confidence": round(confidence, 4)
                })
                # Store scores for target sounds, even when they are not in top 10.
        diagnostic_predictions = [
            {
                "sound": label,
                "confidence": round(float(patch_scores[index]), 4)
            }
            for index, label in diagnostic_indices
        ]

        diagnostic_predictions.sort(
            key=lambda item: item["confidence"],
            reverse=True
        )
        segments.append({
            "start_seconds": round(start_time, 2),
            "end_seconds": round(end_time, 2),
            "predictions": predictions,
            "diagnostic_predictions": diagnostic_predictions
        })

    return {
        "audio_file": os.path.basename(audio_path),
        "duration_seconds": round(duration, 2),
        "sample_rate": TARGET_SAMPLE_RATE,
        "model": "Google YAMNet",
        "total_sound_classes": len(class_names),
        "total_segments": len(segments),
        "segments": segments
    }
