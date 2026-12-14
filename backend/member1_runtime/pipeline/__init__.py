"""
ALM Member 1 audio pipeline: the single entry point for Member 3.

    from pipeline import AudioPipeline

    pipeline = AudioPipeline()
    result = pipeline.run("sample_audio/test11.wav")
    result.status              # "success" | "partial_success" | "failed"
    result.combined_json_path  # results/pipeline/run_<id>/combined_result.json
    result.data                # the combined result as a dict

See docs/MEMBER3_HANDOVER.md and docs/API_CONTRACT.md.
Heavy libraries (PyTorch, TensorFlow, pyannote) are imported only when a
stage that needs them actually runs.
"""

from .audio_pipeline import AudioPipeline
from .exceptions import (InputValidationError, OutputDirectoryError, PipelineConfigError,
                         PipelineError, StageError)
from .schemas import (PIPELINE_VERSION, SCHEMA_VERSION, PipelineConfig, PipelineResult,
                      StageResult, validate_combined_result)

__all__ = [
    "AudioPipeline", "PipelineConfig", "PipelineResult", "StageResult",
    "validate_combined_result", "SCHEMA_VERSION", "PIPELINE_VERSION",
    "PipelineError", "PipelineConfigError", "InputValidationError",
    "OutputDirectoryError", "StageError",
]
