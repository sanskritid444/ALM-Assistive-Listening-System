
import soundfile as sf
import numpy as np
import torch

from scipy.signal import resample_poly
from math import gcd

from silero_vad import load_silero_vad, get_speech_timestamps


class VADProcessor:

    def __init__(self):
        torch.set_num_threads(1)

        print("Loading Silero VAD model...")
        self.model = load_silero_vad()
        print("Silero VAD model loaded successfully.")

    def load_audio(self, audio_path):

        audio, sample_rate = sf.read(audio_path)

        # Convert stereo to mono
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)

        audio = audio.astype(np.float32)
        audio = np.nan_to_num(audio)

        # Convert sample rate to 16 kHz
        if sample_rate != 16000:
            common = gcd(sample_rate, 16000)

            audio = resample_poly(
                audio,
                16000 // common,
                sample_rate // common
            ).astype(np.float32)

        return torch.from_numpy(audio), 16000

    def detect_speech(self, audio_path):

        audio, sample_rate = self.load_audio(audio_path)

        if audio.numel() == 0:
            raise ValueError("Audio file is empty.")

        timestamps = get_speech_timestamps(
            audio,
            self.model,
            sampling_rate=sample_rate,
            threshold=0.5,
            min_speech_duration_ms=250,
            min_silence_duration_ms=100,
            speech_pad_ms=100,
            return_seconds=True
        )

        segments = []

        for index, segment in enumerate(timestamps, start=1):

            start = round(segment["start"], 3)
            end = round(segment["end"], 3)

            segments.append({
                "segment_id": index,
                "start": start,
                "end": end,
                "duration": round(end - start, 3),
                "label": "speech"
            })

        total_duration = round(audio.numel() / sample_rate, 3)

        return {
            "audio_file": str(audio_path),
            "sample_rate": sample_rate,
            "total_duration": total_duration,
            "speech_segments": segments,
            "speech_segment_count": len(segments)
        }
