# ResUp Models

Standalone release tooling. ResUp bundles no weights; users explicitly choose downloads. No app checkout is required. Edit only `models/*.yaml` for model data. Never edit or commit generated manifests, weights or ONNX files.

## Local workflow

Use Python 3.11–3.13 (workflow: 3.12). Catalog work needs only PyYAML:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python release.py lint
python -m unittest -v
```

Lint lists blockers, not approvals. Tests use temporary synthetic bytes for hashing and metadata only, not valid inference graphs. Each flat YAML mapping has a closed field set. IDs and case-insensitive filenames must be unique. Selection is explicit; any selected blocker aborts the entire build.

## Manual Actions on main

1. **Inspect sources**: authorize downloading selected originals by comma-separated IDs. Even blocked recipes with a supported pinned URL can be inspected. Streams bytes to a hash and reports size and digest; no loading or storage. Independently confirm author, version and digest before recording source_sha256.
2. **Build and verify**: set status to candidate after adding HTTPS decision links for source_review and artifact_review (including conversion, hosting, visibility and retention rights), plus full notice text. Public repository artifacts are not private. Linux builds once, staging an unverified artifact for one day. After Linux, Windows and macOS CPU checks, the final job attests files and uploads resup-models-candidate-N for up to 30 days. No tag or release. Require attestation support. Only download from successful builds.
3. Extract the candidate. On macOS run `shasum -a 256 -c SHA256SUMS` and `shasum -a 256 SHA256SUMS`. Compare the latter digest with the run summary and save it with the run ID. Test the ONNX locally using the included manifest (empty URLs, local files only). The report records recipes and required CPU platforms; see job logs for measured values.
4. **Draft tested candidate** is optional. Protect main and workflow changes. Require independent approval, no self-review and main only on the model-release environment, with environment-only secret MODEL_RELEASE_ENABLED=yes. After local testing add the redistribution_review HTTPS decision link, set status to ready and reason to null. Reviewers must check actual rights, notices and local results; links alone prove nothing. Dispatch with the same IDs, successful build run ID, saved checksum and unused vX.Y.Z. The job checks provenance and exact recipe and file matches, replaces local manifest URLs, drops the stale checksums and creates a draft without converting. Changed recipes, expired artifacts or a different rerun require fresh testing. Never publish automatically.

- The three official Real-ESRGAN release paths are candidates. Checkpoint hashes are unknown; repository BSD terms alone do not prove weight rights. RRDBNet uses strict state keys, EMA preferred, CPU weights-only loading, no unsafe fallback. Use an isolated patched environment even with verified inputs.
- UltraSharp V2 Lite is the author's RealPLKSR ONNX, not DAT2. The pinned HF revision's LFS metadata and license label were checked, not the bytes. Review [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) including noncommercial scope before any distribution. I/O names and tiling are provisional.
- Nomos8k SPAN uses Spandrel 0.4.1 with torchvision 0.24.1 after weights-only deserialization. For offline builds use weights/4x-nomos8k-span.pth. The pin and license label are from OpenModelDB, not independent permission to redistribute.

After approval to install inference dependencies, install `python -m pip install -r cpu.txt`. For RRDB conversion only, also install `torch==2.9.1` (Linux CPU: add `--index-url https://download.pytorch.org/whl/cpu`). Place approved local originals in `weights/` using the source URL basename.

After clearance, use these commands for optional offline builds:

```sh
python release.py build --ids 4x-realesrgan-x4plus
python release.py verify --ids 4x-realesrgan-x4plus
```

Move old dist/ aside first. Only inspect and build --fetch download originals. Input pins are checked before loading; final ONNX hashes come from actual bytes. Metadata is deterministic for identical inputs, not necessarily exports across toolchains.

## Validation and release

No real conversion, runtime, accelerator or hosted workflow has been tested yet. The CPU gate checks opset 17, self-contained graph, names, FP32 I/O, seeded RGB NCHW [0,1] input at the configured tile size, scaled shape, finite nonconstant output and broad range (raw overshoot allowed; ResUp clamps). RRDB exports also require PyTorch parity (MAE ≤ 1e-4, maximum error ≤ 0.01). Direct ONNX smoke checks cannot prove RGB semantics or fidelity. Compare known images against author examples and test odd image edges, overlap seams and alpha in the app before adoption. x2plus requires even padded tiles for pixel unshuffle. A prior community x2plus build hit `Error in building plan` on M2 CoreML. Keep CoreML disabled. Test CoreML on M2 and other Apple hardware, Windows DirectML and Linux CUDA separately where supported; record OS, device, provider placement, fallback, startup, memory and image parity. CPU success is not GPU evidence.
