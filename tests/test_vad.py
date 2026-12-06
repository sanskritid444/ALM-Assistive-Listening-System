
import json
import time
import numpy as np
import soundfile as sf

from pathlib import Path
from audio_processing.vad_processor import VADProcessor


BASE_DIR = Path(__file__).resolve().parents[1]

AUDIO_PATH = BASE_DIR / "sample_audio" / "test11.wav"
RESULTS_DIR = BASE_DIR / "results"


def main():

    RESULTS_DIR.mkdir(exist_ok=True)

    print("\n========== SILERO VAD TEST ==========\n")

    if not AUDIO_PATH.exists():
        raise FileNotFoundError(f"Audio not found: {AUDIO_PATH}")

    vad = VADProcessor()

    # Test 1: Detect speech
    print("\nTEST 1: Speech detection")

    start_time = time.time()

    result = vad.detect_speech(AUDIO_PATH)

    processing_time = round(time.time() - start_time, 3)

    print("Audio duration:", result["total_duration"], "seconds")
    print("Speech segments:", result["speech_segment_count"])
    print("Processing time:", processing_time, "seconds")

    for segment in result["speech_segments"]:
        print(
            f"Segment {segment['segment_id']}: "
            f"{segment['start']}s - {segment['end']}s "
            f"({segment['duration']}s)"
        )

    speech_status = (
        "PASS" if result["speech_segment_count"] > 0 else "FAIL"
    )

    # Test 2: Detect silence
    print("\nTEST 2: Silence detection")

    silence_path = RESULTS_DIR / "temporary_silence.wav"

    silence_audio = np.zeros(2 * 16000, dtype=np.float32)
    sf.write(str(silence_path), silence_audio, 16000)

    silence_result = vad.detect_speech(silence_path)

    silence_status = (
        "PASS" if silence_result["speech_segment_count"] == 0
        else "FAIL"
    )

    print("Silence detection:", silence_status)

    # Save test results
    result["processing_time_seconds"] = processing_time
    result["speech_test_status"] = speech_status
    result["silence_test_status"] = silence_status

    json_path = RESULTS_DIR / "vad_results.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    report_path = RESULTS_DIR / "vad_test_results.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("SILERO VAD TEST REPORT\n")
        file.write("=====================\n\n")

        file.write(f"Audio duration: {result['total_duration']} seconds\n")
        file.write(f"Speech segments: {result['speech_segment_count']}\n")
        file.write(f"Processing time: {processing_time} seconds\n\n")

        for segment in result["speech_segments"]:
            file.write(
                f"Segment {segment['segment_id']}: "
                f"{segment['start']}s - {segment['end']}s\n"
            )

        file.write(f"\nSpeech detection: {speech_status}\n")
        file.write(f"Silence detection: {silence_status}\n")

    silence_path.unlink(missing_ok=True)

    print("\n========== SUMMARY ==========")
    print("Speech detection:", speech_status)
    print("Silence detection:", silence_status)
    print("\nSaved:", json_path)
    print("Saved:", report_path)


if __name__ == "__main__":
    main()
