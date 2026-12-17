# Speech deepfake detection

This repository contains the model probes, scoring functions, data readers, and evaluation utilities used by the paper.

```text
PROJECT_ROOT=<PROJECT_ROOT>
DATA_ROOT=<DATA_ROOT>
MODEL_ROOT=<MODEL_ROOT>
OUTPUT_ROOT=<OUTPUT_ROOT>
```

Install the package with `pip install -e <PACKAGE_ROOT>`. The evaluation entry point is `audio_detect_lm.runners.score_zero_shot`; supply `<CONFIG_FILE>` with dataset protocol files, model identifiers, and output locations filled in for your environment.

The code expects compatible versions of PyTorch, Transformers, and the packages listed in `methods/audio_detect_lm/pyproject.toml`. Model checkpoints and dataset files must be obtained separately.
