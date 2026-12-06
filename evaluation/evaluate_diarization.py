
import json
from pathlib import Path

from pyannote.core import Annotation, Segment,Timeline
from pyannote.metrics.diarization import DiarizationErrorRate


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

GROUND_TRUTH_FILE = (
    PROJECT_ROOT / "evaluation" / "ground_truth"
    / "two_people_clear.json"
)

PREDICTION_FILE = (
    PROJECT_ROOT / "results" / "diarization"
    / "two_people_clear_results.json"
)

REPORT_FILE = (
    PROJECT_ROOT / "evaluation" / "reports"
    / "two_people_clear_evaluation.json"
)


def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def create_annotation(segments, speaker_key="speaker"):
    annotation = Annotation()

    for item in segments:
        speaker = item[speaker_key]
        start = float(item["start"])
        end = float(item["end"])

        if start < end:
            annotation[Segment(start, end)] = speaker

    return annotation


def main():

    print("\nLoading ground truth and pyannote predictions...")

    ground_truth_data = load_json(GROUND_TRUTH_FILE)
    prediction_data = load_json(PREDICTION_FILE)

    reference = create_annotation(
        ground_truth_data["segments"]
    )

    hypothesis = create_annotation(
        prediction_data["segments"]
    )

    print("Ground truth segments:",
          len(ground_truth_data["segments"]))

    print("Predicted segments:",
          len(prediction_data["segments"]))

    print("Reference speakers:",
          ground_truth_data["speakers"])

    print("Predicted speakers:",
          prediction_data["speaker_labels"])

    # Calculate diarization metrics
    metric = DiarizationErrorRate(
    collar=0.25,
    skip_overlap=False
)

    # Evaluate across the complete recording
    uem = Timeline()
    uem.add(Segment(0, ground_truth_data["duration"]))

    der = metric(reference, hypothesis, uem=uem)

    components = metric.compute_components(
        reference,
        hypothesis,
        uem=uem
    )

    total = components["total"]
    print("\n--- DER DEBUG INFORMATION ---")
    print("Reference annotation:", reference)
    print("Hypothesis annotation:", hypothesis)
    print("UEM:", uem)
    print("Raw components:", components)
    print("Total reference duration:", total)
    print("DER returned by metric:", der)

    missed = components["missed detection"]
    false_alarm = components["false alarm"]
    confusion = components["confusion"]

    missed_rate = missed / total if total else 0
    false_alarm_rate = false_alarm / total if total else 0
    confusion_rate = confusion / total if total else 0

    # Save evaluation report
    report = {
        "audio_file": ground_truth_data["audio_file"],
        "reference_segments": len(ground_truth_data["segments"]),
        "predicted_segments": len(prediction_data["segments"]),
        "reference_speakers": len(ground_truth_data["speakers"]),
        "predicted_speakers": prediction_data["detected_speakers"],
        "collar_seconds": 0.25,
        "skip_overlap": False,
        "diarization_error_rate": der,
        "missed_speech_rate": missed_rate,
        "false_alarm_rate": false_alarm_rate,
        "speaker_confusion_rate": confusion_rate,
        "processing_time_seconds":
            prediction_data["processing_time_seconds"],
        "recording_duration_seconds":
            ground_truth_data["duration"]
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== DIARIZATION EVALUATION ==========")

    print(f"DER: {der * 100:.2f}%")
    print(f"Missed speech: {missed_rate * 100:.2f}%")
    print(f"False alarm: {false_alarm_rate * 100:.2f}%")
    print(f"Speaker confusion: {confusion_rate * 100:.2f}%")

    print("\nProcessing time:",
          prediction_data["processing_time_seconds"], "seconds")

    print("\nEvaluation report saved to:")
    print(REPORT_FILE)


if __name__ == "__main__":
    main()
