# Manifest: ALM Pipeline v1.0.0

Every file in `ALM_pipeline_v1.zip`, where it goes, and a SHA-256 prefix to check it.
All files are NEW: none overwrites an existing project file.

| File in ZIP | Destination | Bytes | SHA-256 (first 16) | Purpose |
|---|---|---:|---|---|
| `pipeline/__init__.py` | `D:\member1\member1_audio_ml\pipeline\__init__.py` | 1183 | `b01198c222ac0519…` | Public API: AudioPipeline, PipelineConfig, PipelineResult, exceptions |
| `pipeline/adapters.py` | `D:\member1\member1_audio_ml\pipeline\adapters.py` | 7075 | `4c484ad5be7c3b55…` | Thin adapters calling the 5 existing modules unchanged (lazy loading) |
| `pipeline/audio_pipeline.py` | `D:\member1\member1_audio_ml\pipeline\audio_pipeline.py` | 19140 | `37940a86d7b7cf68…` | AudioPipeline orchestration: branches, fallback, run folders, errors |
| `pipeline/audio_validation.py` | `D:\member1\member1_audio_ml\pipeline\audio_validation.py` | 5162 | `6e554078e1c8355f…` | Reusable input validation, metadata, SHA-256 |
| `pipeline/exceptions.py` | `D:\member1\member1_audio_ml\pipeline\exceptions.py` | 1131 | `ea5a36ba0c89f955…` | Pipeline exception classes |
| `pipeline/result_formatter.py` | `D:\member1\member1_audio_ml\pipeline\result_formatter.py` | 19724 | `08127efd96d8d365…` | Combined JSON building, speaker association, status rules, sanitising |
| `pipeline/schemas.py` | `D:\member1\member1_audio_ml\pipeline\schemas.py` | 11500 | `602c01557b569a51…` | Schema 1.0 constants, PipelineConfig, StageResult, PipelineResult, validator |
| `scripts/run_pipeline.py` | `D:\member1\member1_audio_ml\scripts\run_pipeline.py` | 6739 | `87e50521051b4b5d…` | Command-line entry point |
| `tests/test_result_formatter.py` | `D:\member1\member1_audio_ml\tests\test_result_formatter.py` | 18193 | `36815c43271f8595…` | Fast unit tests: formatting, schema, status, validation |
| `tests/test_pipeline_integration.py` | `D:\member1\member1_audio_ml\tests\test_pipeline_integration.py` | 26254 | `a9ff32cb19f5ef34…` | Mocked pipeline/CLI tests + optional real-model tests |
| `tests/fixtures/README.md` | `D:\member1\member1_audio_ml\tests\fixtures\README.md` | 806 | `66c77177082eda18…` | Explains test fixtures (none stored) |
| `docs/PIPELINE_ARCHITECTURE.md` | `D:\member1\member1_audio_ml\docs\PIPELINE_ARCHITECTURE.md` | 9863 | `49bbef1ff8a5ef09…` | Architecture, branches, sample rates, lifecycle, errors |
| `docs/API_CONTRACT.md` | `D:\member1\member1_audio_ml\docs\API_CONTRACT.md` | 12595 | `5f5f4980c15a5c4c…` | Python API, CLI and JSON schema 1.0 |
| `docs/MEMBER3_HANDOVER.md` | `D:\member1\member1_audio_ml\docs\MEMBER3_HANDOVER.md` | 7914 | `5ee4d564c08b6d54…` | Integration guide for Member 3 |
| `docs/KNOWN_LIMITATIONS.md` | `D:\member1\member1_audio_ml\docs\KNOWN_LIMITATIONS.md` | 4231 | `b279923b264426df…` | Known limitations and deferred work |
| `docs/PLACEMENT_GUIDE.md` | `D:\member1\member1_audio_ml\docs\PLACEMENT_GUIDE.md` | 3090 | `44a1dc5457d16609…` | Where to extract, PowerShell steps |
| `results/pipeline/.gitkeep` | `D:\member1\member1_audio_ml\results\pipeline\.gitkeep` | 0 | `e3b0c44298fc1c14…` | Keeps the (empty) run-output folder |
| `docs/MANIFEST.md` | `D:\member1\member1_audio_ml\docs\MANIFEST.md` | - | - | This file |

Check a file in PowerShell: `(Get-FileHash pipeline\audio_pipeline.py -Algorithm SHA256).Hash`

Existing project files modified: **none**.
