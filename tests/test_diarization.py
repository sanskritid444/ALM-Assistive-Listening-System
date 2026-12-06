
import os
import json
import time

from audio_processing.diarization_processor import DiarizationProcessor


def main():

    test_files = [
        {
            "file": "one_person_speaking.wav",
            "expected_speakers": 1
        },
        {
            "file": "test11.wav",
            "expected_speakers": 2
        }
    ]

    processor = DiarizationProcessor(clustering_threshold=0.85)

    audio_folder = "sample_audio"
    output_folder = "results/diarization"

    os.makedirs(output_folder, exist_ok=True)

    for test in test_files:

        audio_path = os.path.join(audio_folder, test["file"])
        expected_speakers = test["expected_speakers"]

        print("\n" + "=" * 50)
        print(f"Testing: {test['file']}")
        print(f"Expected speakers: {expected_speakers}")
        print("=" * 50)

        start_time = time.time()

        results = processor.diarize(
            audio_path,
            num_speakers=expected_speakers
        )

        processing_time = round(time.time() - start_time, 2)

        detected_speakers = sorted(set(
            item["speaker"] for item in results
        ))

        print(f"\nProcessing time: {processing_time} seconds")
        print(f"Expected speakers: {expected_speakers}")
        print(f"Detected speakers: {len(detected_speakers)}")
        print(f"Total segments: {len(results)}")

        for segment in results:
            print(
                f"{segment['start']}s - {segment['end']}s | "
                f"{segment['speaker']}"
            )

        output = {
            "audio_file": test["file"],
            "expected_speakers": expected_speakers,
            "detected_speakers": len(detected_speakers),
            "processing_time": processing_time,
            "total_segments": len(results),
            "segments": results
        }

        filename = os.path.splitext(test["file"])[0]
        output_path = os.path.join(
            output_folder,
            f"{filename}_known_count_results.json"
        )

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(output, file, indent=4)

        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
