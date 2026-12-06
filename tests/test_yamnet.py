
import json
import os
import time

from yamnet.yamnet_processor import detect_environmental_sounds


def main():

    audio_path = os.path.join("sample_audio", "environment_test.wav")

    results_dir = os.path.join("results", "yamnet")
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 55)
    print("YAMNet TIMESTAMPED ENVIRONMENTAL SOUND DETECTION")
    print("=" * 55)

    start_time = time.time()

    results = detect_environmental_sounds(
        audio_path=audio_path,
        top_k=10,
        min_confidence=0.0
    )

    processing_time = time.time() - start_time

    results["processing_time_seconds"] = round(processing_time, 3)

    print("\nAudio:", results["audio_file"])
    print("Duration:", results["duration_seconds"], "seconds")
    print("Total segments:", results["total_segments"])
    print("Processing time:", round(processing_time, 3), "seconds")

    print("\nTimestamped sound predictions:")
    print("-" * 55)

    for segment in results["segments"]:

        print(
            f"\n[{segment['start_seconds']}s - "
            f"{segment['end_seconds']}s]"
        )

        for prediction in segment["predictions"]:

            print(
                f"  {prediction['sound']}: "
                f"{prediction['confidence']:.2%}"
            )

    # Save JSON results.
    json_path = os.path.join(
        results_dir, "yamnet_results.json"
    )

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    # Save readable text results.
    txt_path = os.path.join(
        results_dir, "yamnet_results.txt"
    )

    with open(txt_path, "w", encoding="utf-8") as file:

        file.write("YAMNet Timestamped Sound Detection\n")
        file.write("=" * 50 + "\n")
        file.write(f"Audio: {results['audio_file']}\n")
        file.write(f"Duration: {results['duration_seconds']} seconds\n")
        file.write(f"Processing time: {processing_time:.3f} seconds\n")

        for segment in results["segments"]:

            file.write(
                f"\n[{segment['start_seconds']}s - "
                f"{segment['end_seconds']}s]\n"
            )

            for prediction in segment["predictions"]:
                file.write(
                    f"  {prediction['sound']}: "
                    f"{prediction['confidence']:.2%}\n"
                )

    print("\nResults saved:")
    print(json_path)
    print(txt_path)

    print("\nYAMNet test completed!")


if __name__ == "__main__":
    main()
