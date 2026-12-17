# Audio detection modules

This package contains audio input handling, frozen model probes, codebook-aware scoring, and evaluation utilities.

## Configuration

Set `DATA_ROOT`, `MODEL_ROOT`, and `OUTPUT_ROOT` to the corresponding local directories. Replace the placeholders in `<CONFIG_FILE>` with a protocol file and a model checkpoint identifier or location.

Install with `pip install -e <PACKAGE_ROOT>`, then run the evaluation module with the completed configuration:

```text
python -m audio_detect_lm.runners.score_zero_shot --config <CONFIG_FILE>
```

Datasets, checkpoints, cached features, and generated results are not included.
