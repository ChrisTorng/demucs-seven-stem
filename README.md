# demucs-seven-stem

![Project preview](docs/project-preview.webp)

Actual sample-aligned sum and residual verification using synthetic signals, not model inference.

Separate a mix into six Demucs `htdemucs_6s` stems plus a residual. Each pass processes the previous residual and accumulates corresponding stems. The accumulated stems plus final residual reconstruct the input in the same sample domain.

## Install

Python 3.11, FFmpeg and a suitable PyTorch build (CUDA optional):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

## Usage

```sh
demucs-seven-stem song.wav --device cuda
demucs-seven-stem song.wav --passes 3 --device cpu
```

Default: two passes, six accumulated stems, `final_residual.wav` and `manifest.json`, using 64-bit float WAV. Intermediate stems/residuals are not retained unless requested.

Options: `--keep-pass-stems`, `--keep-pass-residuals`, `--no-accumulated-stems`, `--no-final-residual`, `--wav-subtype FLOAT` (32-bit float), `--model`, `--model-repo`. The manifest includes peak, RMS and reconstruction errors. No normalization or clipping is applied.

Sample-aligned summing and reference difference operations are also available; use `--help` for options.

## License

[MIT License](LICENSE).
