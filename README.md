# ResUp Models

This is the model catalog for [ResUp](https://github.com/RUBisco0211/resup), a desktop image upscaler. ResUp comes without model weights. You choose which models to download and use locally.

**Availability:** All five models have passed private inference tests. No model pack has been released yet.

## Choose a model

| Model | Scale | Best suited for | Architecture | Tile / overlap (px) |
| --- | ---: | --- | --- | ---: |
| [Real-ESRGAN x2plus](models/2x-realesrgan-x2plus.yaml) | 2× | Photos that need a modest enlargement | RRDBNet, 23 blocks | 512 / 48 |
| [Real-ESRGAN x4plus](models/4x-realesrgan-x4plus.yaml) | 4× | General-purpose photo restoration | RRDBNet, 23 blocks | 256 / 24 |
| [Real-ESRGAN x4plus Anime 6B](models/4x-realesrgan-x4plus-anime-6b.yaml) | 4× | Anime, illustrations and clean line art | RRDBNet, 6 blocks | 256 / 24 |
| [Nomos8k SPAN otf_strong](models/4x-nomos8k-span.yaml) | 4× | Photos with heavy noise or compression artifacts | SPAN | 512 / 16 |
| [UltraSharp V2 Lite](models/4x-ultrasharp-v2-lite.yaml) | 4× | Crisp edges and fine textures | RealPLKSR | 256 / 24 |

## Usage notes

- **Preview a crop first.** Strong restoration can smooth away texture, and sharpening can exaggerate noise. Keep the original, especially when faces or small text matter.
- **Use the same model on every platform.** The catalog targets single-file FP32 ONNX models (opset 17, RGB, NCHW, 0–1). You don’t need separate GPU weights. Hardware acceleration depends on the device and runtime.
- **Check the model terms below.** In particular, UltraSharp V2 Lite is for noncommercial use unless you have separate permission.

On macOS, Auto prefers CoreML except for UltraSharp V2 Lite, which defaults to CPU. On Windows and Linux the tested backends are DirectML and CUDA respectively. Nomos8k is not suitable for full-strength random noise.

## Model credits and sources

ResUp did not train these models. The links below point to the original releases or model records, not third-party ONNX conversions.

- **Real-ESRGAN** © 2021 [Xintao Wang](https://github.com/xinntao/Real-ESRGAN) and contributors. Official checkpoints: [x2plus v0.2.1](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.1), [x4plus v0.1.0](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0) and [x4plus Anime 6B v0.2.2.4](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.2.4). The project uses [BSD-3-Clause](licenses/Real-ESRGAN.txt). Whether that license also covers redistribution of the checkpoints is not explicit.
- **Nomos8k SPAN otf_strong** is listed by [Phhofm / Phips](https://github.com/Phhofm/models). [OpenModelDB](https://openmodeldb.info/models/4x-Nomos8k-span-otf-strong) credits **Helaman** and lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [model recipe](models/4x-nomos8k-span.yaml) identifies the original checkpoint and its SHA-256.
- **UltraSharp V2 Lite** by [Kim2091](https://huggingface.co/Kim2091/UltraSharpV2/blob/0d73a3fcc798ad4bc612db25bd30c18680265809/4x-UltraSharpV2_Lite_fp32_op17.onnx). The author supplies the ONNX file under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Credit the author, retain the license link, identify changes and share distributed adaptations under the same or a compatible license.

## How we prepare the models

Our [GitHub Actions workflow](.github/workflows/build.yml) checks the SHA-256 of each upstream file against its [recipe](models/). For Real-ESRGAN and Nomos8k, we load the original PyTorch checkpoints in weights-only mode and [export them to FP32 ONNX](scripts/inference.py) at opset 17, without retraining or quantization. We compare the ONNX outputs with PyTorch. For UltraSharp V2 Lite, we verify the author's ONNX file and keep it byte-for-byte unchanged.

Linux, macOS and Windows runners test the same ONNX files with ONNX Runtime on CPU. The generated manifest records the SHA-256 of each final file. Build logs (repository access required): [Real-ESRGAN](https://github.com/RUBisco0211/resup-models/actions/runs/50638434073) · [Nomos8k](https://github.com/RUBisco0211/resup-models/actions/runs/50710170394) · [UltraSharp V2 Lite](https://github.com/RUBisco0211/resup-models/actions/runs/50702320819).

## License

The original scripts, workflows and configuration in this repository are licensed under the [MIT License](LICENSE). Model weights, third-party software and test images are not covered by this grant. See the upstream notices for their terms.

[Sources and licenses](docs/UPSTREAM.md) · [Validation and release checklist](docs/RELEASE.md) · [Maintainer guide](docs/MAINTAINING.md)
