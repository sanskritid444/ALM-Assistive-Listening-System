"""
Exceptions used by the ALM audio pipeline.

Rule of thumb
-------------
* Problems with a *recording* or a *model* do NOT raise out of
  `AudioPipeline.run()`: they are recorded in the result (status
  "failed" / "partial_success") so callers always get a structured answer.
* Exceptions are raised only for programming / setup mistakes that the
  caller must fix (invalid configuration, output folder not writable).
"""


class PipelineError(Exception):
    """Base class for every error defined by the pipeline package."""


class PipelineConfigError(PipelineError):
    """The pipeline was configured incorrectly (e.g. unknown diarization source)."""


class InputValidationError(PipelineError):
    """The input recording is missing, unsupported, unreadable or empty."""


class OutputDirectoryError(PipelineError):
    """The run folder could not be created or written to."""


class StageError(PipelineError):
    """A processing stage (noise reduction, VAD, ...) could not produce a result."""

    def __init__(self, stage: str, message: str):
        super().__init__(f"{stage}: {message}")
        self.stage = stage
