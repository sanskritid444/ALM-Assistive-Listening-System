# Placement Guide: ALM Pipeline v1.0.0

## Where the files go

Extract the ZIP **into the project root**:

`D:\member1\member1_audio_ml`

The ZIP contains only new files. None of them exists in the project today, so
nothing is replaced. See `docs\MANIFEST.md` for every file and its checksum.

```
D:\member1\member1_audio_ml\
├── pipeline\                         NEW package
│   ├── __init__.py
│   ├── adapters.py
│   ├── audio_pipeline.py
│   ├── audio_validation.py
│   ├── exceptions.py
│   ├── result_formatter.py
│   └── schemas.py
├── scripts\                          NEW
│   └── run_pipeline.py
├── tests\                            EXISTING folder: 2 files + 1 folder added
│   ├── test_pipeline_integration.py
│   ├── test_result_formatter.py
│   └── fixtures\README.md
├── docs\                             NEW
│   ├── API_CONTRACT.md
│   ├── KNOWN_LIMITATIONS.md
│   ├── MANIFEST.md
│   ├── MEMBER3_HANDOVER.md
│   ├── PIPELINE_ARCHITECTURE.md
│   └── PLACEMENT_GUIDE.md
└── results\                          EXISTING folder: 1 folder added
    └── pipeline\.gitkeep
```

Existing files are **not modified**: `audio_processing\*`, `noise_reduction\*`,
`models\*`, `yamnet\*`, `evaluation\*`, all existing `tests\*.py`,
`config.py`, `requirements.txt`, `README.md`, `setup_model.py`, `pip_freeze.txt`.

## Steps (PowerShell)

1. Back up the project (or commit it to git):
   ```powershell
   Compress-Archive -Path D:\member1\member1_audio_ml\* -DestinationPath D:\member1\backup_before_pipeline.zip
   ```
   (Exclude `venv` if the archive gets too large.)
2. Extract:
   ```powershell
   Expand-Archive -Path "$HOME\Downloads\ALM_pipeline_v1.zip" -DestinationPath D:\member1\member1_audio_ml
   ```
   `Expand-Archive` stops with an error if a file already exists. If that
   happens, **stop and check the conflict** instead of using `-Force`.
   (In File Explorer: "Extract All…" and set the destination to exactly
   `D:\member1\member1_audio_ml`, not a new sub-folder.)
3. Check the layout:
   ```powershell
   cd D:\member1\member1_audio_ml
   Test-Path pipeline\audio_pipeline.py, scripts\run_pipeline.py, docs\MEMBER3_HANDOVER.md
   ```
   All three should print `True`.
4. Activate the existing environment and run the fast tests:
   ```powershell
   .\venv\Scripts\Activate.ps1
   python -m unittest tests.test_result_formatter tests.test_pipeline_integration -v
   ```
5. Run the pipeline (see `docs\MEMBER3_HANDOVER.md` §7).

Do not run `python -m unittest discover`: it would also import the older
script-style tests (`test_yamnet.py`, `test_diarization.py`, …), which
import TensorFlow, pyannote and DeepFilterNet when loaded (slow, and they
contain no unittest test cases). Name the two new test modules explicitly.

## Not included (on purpose)

`venv`, Whisper weights, Hugging Face / TF Hub / DeepFilterNet caches,
`sample_audio` recordings, `__pycache__` folders and run results.
