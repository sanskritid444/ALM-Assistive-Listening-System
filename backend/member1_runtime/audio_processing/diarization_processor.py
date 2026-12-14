
import torch

from pyannote.audio import Pipeline
from pyannote.audio.core.task import Specifications, Problem, Resolution
from pyannote.audio.core import pipeline as pipeline_module
from pyannote.audio.core import model as model_module


# Preserve original Hugging Face download functions
_original_pipeline_download = pipeline_module.hf_hub_download
_original_model_download = model_module.hf_hub_download


def compatible_hf_hub_download(original_function):
    def wrapper(*args, **kwargs):
        old_token = kwargs.pop("use_auth_token", None)

        if old_token is not None:
            kwargs["token"] = old_token

        return original_function(*args, **kwargs)

    return wrapper


# Apply compatibility to both Pyannote modules
pipeline_module.hf_hub_download = compatible_hf_hub_download(
    _original_pipeline_download
)

model_module.hf_hub_download = compatible_hf_hub_download(
    _original_model_download
)


class DiarizationProcessor:

    def __init__(self, clustering_threshold=None):

        torch.serialization.add_safe_globals([
            torch.torch_version.TorchVersion,
            Specifications,
            Problem,
            Resolution
        ])

        print("Loading speaker diarization model...")

        self.pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=True
        )

        if self.pipeline is None:
            raise RuntimeError("Could not load pyannote model.")

        if clustering_threshold is not None:
            parameters = self.pipeline.parameters(instantiated=True)
            parameters["clustering"]["threshold"] = clustering_threshold
            self.pipeline.instantiate(parameters)

        print("Speaker diarization model loaded successfully.")

        print(
            "Clustering threshold:",
            self.pipeline.parameters(instantiated=True)["clustering"]["threshold"]
        )

    def diarize(self, audio_path):

        print(f"Processing audio: {audio_path}")

        diarization = self.pipeline(audio_path)

        results = []

        for turn, _, speaker in diarization.itertracks(yield_label=True):

            results.append({
                "speaker": speaker,
                "start": round(turn.start, 2),
                "end": round(turn.end, 2),
                "duration": round(turn.end - turn.start, 2)
            })

        return results
