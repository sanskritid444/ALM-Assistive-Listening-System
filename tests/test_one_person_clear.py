
import json
import time
from pathlib import Path

from audio_processing.diarization_processor import DiarizationProcessor


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

AUDIO_FILE = PROJECT_ROOT / "sample_audio" / "one_person_clear.wav"

OUTPUT_DIR = PROJECT_ROOT / "results" / "diarization"
OUTPUT_FILE = OUTPUT_DIR / "one_person_clear_results.json"


def main():

    print("\n========== SINGLE SPEAKER DIARIZATION TEST ==========\n")

    if not AUDIO_FILE.exists():
        raise FileNotFoundError(f"Audio file not found: {AUDIO_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load the existing pretrained model
    processor = DiarizationProcessor()

    # Run automatic diarization (no speaker count supplied)
    print("\nRunning automatic speaker diarization...")

    start_time = time.time()

    segments = processor.diarize(str(AUDIO_FILE))

    processing_time = round(time.time() - start_time, 2)

    # Identify unique speaker labels
    speakers = sorted(set(
        segment["speaker"] for segment in segments
    ))

    # Display results
    print("\n========== RESULTS ==========")

    print(f"Audio file: {AUDIO_FILE.name}")
    print(f"Detected speakers: {len(speakers)}")
    print(f"Speaker labels: {speakers}")
    print(f"Speech segments: {len(segments)}")
    print(f"Processing time: {processing_time} seconds")

    if segments:
        print("\nDetected speech segments:")

        for index, segment in enumerate(segments, start=1):
            print(
                f"{index}. {segment['speaker']} | "
                f"{segment['start']}s - {segment['end']}s | "
                f"Duration: {segment['duration']}s"
            )
    else:
        print("\nWARNING: No speech segments detected.")

    # Save results
    result = {
        "audio_file": AUDIO_FILE.name,
        "detected_speakers": len(speakers),
        "speaker_labels": speakers,
        "processing_time_seconds": processing_time,
        "number_of_segments": len(segments),
        "segments": segments
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    print(f"\nResults saved to: {OUTPUT_FILE}")

    print("\n========== TEST COMPLETED ==========\n")


if __name__ == "__main__":
    main()
