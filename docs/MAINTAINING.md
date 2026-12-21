# Maintaining ResUp Models

Standalone release tooling. ResUp bundles no weights; users explicitly choose downloads. No app checkout is required. Edit only `models/*.yaml` for model data. Never edit or commit generated manifests, weights or ONNX files.

## Local workflow

Use Python 3.11–3.13 (workflow: 3.12). Catalog work needs only PyYAML:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements/base.txt
python -m scripts lint
python -m unittest -v
```

Lint lists blockers, not approvals. Tests use temporary synthetic bytes for hashing and metadata only, not valid inference graphs. Each flat YAML mapping has a closed field set. IDs and case-insensitive filenames must be unique. Selection is explicit; any selected blocker aborts the entire build.

## Manual Actions on main

1. **Inspect sources**: authorize downloading selected originals by comma-separated IDs. Even blocked recipes with a supported pinned URL can be inspected. Streams bytes to a hash and reports size and digest; no loading or storage. Independently confirm author, version and digest before recording source_sha256.
2. **Build and verify**: set status to candidate after adding HTTPS decision links for source_review and artifact_review (including conversion, hosting, visibility and retention rights), plus full notice text. For a public repository, the plan requires ready status and redistribution review before any upload. Linux builds once, staging an unverified artifact for one day. After Linux, Windows and macOS CPU checks, the final job requires attestations for public builds (optional for private builds) and uploads resup-models-candidate-N for up to 30 days. No tag or release. Set ENABLE_PRIVATE_ATTESTATIONS=true where supported. Unattested candidates cannot be promoted. Only download from successful builds.
3. Extract the candidate. On macOS run `shasum -a 256 -c SHA256SUMS` and `shasum -a 256 SHA256SUMS`. Compare the latter digest with the run summary and save it with the run ID. Test the ONNX locally using the included manifest (empty URLs, local files only). The report records recipes and required CPU platforms; see job logs for measured values.
4. **Draft tested candidate** is optional. Protect main and workflow changes. Require independent approval, no self-review and main only on the model-release environment, with environment-only secret MODEL_RELEASE_ENABLED=yes. After local testing add the redistribution_review HTTPS decision link, set status to ready and reason to null. Reviewers must check actual rights, notices and local results; links alone prove nothing. Dispatch with the same IDs, successful build run ID, saved checksum and unused vX.Y.Z. The job checks provenance and exact recipe and file matches, replaces local manifest URLs, drops the stale checksums and creates a draft without converting. Changed recipes, expired artifacts or a different rerun require fresh testing. Never publish automatically.

- The three official Real-ESRGAN release paths are candidates. Checkpoint hashes were measured from official downloads; repository BSD terms alone do not prove weight rights. RRDBNet uses strict state keys, EMA preferred, CPU weights-only loading, no unsafe fallback. Use an isolated patched environment even with verified inputs.
- UltraSharp V2 Lite is the author's RealPLKSR ONNX, not DAT2. The downloaded bytes match the pinned HF LFS digest. Review [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) including noncommercial scope before any distribution. I/O names and tiling are provisional.
- Nomos8k SPAN uses Spandrel 0.4.1 with torchvision 0.24.1 after weights-only deserialization. For offline builds use weights/4x-nomos8k-span.pth. The pin and license label are from OpenModelDB, not independent permission to redistribute.

After approval to install inference dependencies, install `python -m pip install -r requirements/cpu.txt`. For RRDB conversion only, also install `torch==2.9.1` (Linux CPU: add `--index-url https://download.pytorch.org/whl/cpu`). Place approved local originals in `weights/` using the source URL basename.

After clearance, use these commands for optional offline builds:

```sh
python -m scripts build --ids 4x-realesrgan-x4plus
python -m scripts verify --ids 4x-realesrgan-x4plus
```

Move old dist/ aside first. Only inspect and build --fetch download originals. Input pins are checked before loading; final ONNX hashes come from actual bytes. Metadata is deterministic for identical inputs, not necessarily exports across toolchains.

## Assemble a local evaluation bundle

With the verified artifacts extracted into separate folders and no existing dist/:

```sh
python -m scripts assemble .local/tmp/esrgan .local/tmp/pair/lite .local/tmp/nomos/assets
(cd dist && shasum -a 256 -c SHA256SUMS)
```

Use trusted artifacts and compare their fingerprints with the original build summaries. The assembler checks each candidate's files and recipes against the catalog, allowing updated CoreML policy and notices without re-export. It generates a local-only manifest, inventory, checksums and notices. This is not an attestation or a replacement for the release workflow.

CPU verification checks graph structure, FP32 I/O, shapes, finite outputs and RGB ramps. SPAN uses a pinned photograph for conversion parity and treats finite noise overshoot as a warning. Other conversions compare seeded noise. MAE must not exceed 1e-4 or maximum error 0.01. See [release checks](RELEASE.md) and [upstream terms](UPSTREAM.md).
