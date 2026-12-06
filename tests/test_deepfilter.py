
import json
import time
from pathlib import Path

from noise_reduction.deepfilter_processor import DeepFilterProcessor


def main():
    input_file = Path("sample_audio/test11.wav")
    output_file = Path("results/noise_reduction/test11_enhanced.wav")
    report_file = Path("results/noise_reduction/deepfilter_results.json")

    print("Starting DeepFilterNet test...")

    processor = DeepFilterProcessor()

    start_time = time.time()

    result = processor.reduce_noise(
        input_path=input_file,
        output_path=output_file
    )

    processing_time = time.time() - start_time

    result["processing_time_seconds"] = round(processing_time, 3)

    report_file.parent.mkdir(parents=True, exist_ok=True)

    with open(report_file, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    print("\n--- DeepFilterNet Test Results ---")
    print("Status:", result["status"])
    print("Original duration:", result["original_duration"], "seconds")
    print("Enhanced duration:", result["enhanced_duration"], "seconds")
    print("Processing time:", round(processing_time, 3), "seconds")
    print("Enhanced audio:", output_file)
    print("Report saved:", report_file)


if __name__ == "__main__":
    main()
