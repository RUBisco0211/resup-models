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

Scale applies to both dimensions. For example, an 800 × 600 photo becomes 1600 × 1200 at 2× or 3200 × 2400 at 4×. ResUp processes large images in overlapping tiles, so you don’t need to crop your image to the tile size.

## Usage notes

- **Preview a crop first.** Strong restoration can smooth away texture, and sharpening can exaggerate noise. Keep the original, especially when faces or small text matter.
- **Use the same model on every platform.** The catalog targets single-file FP32 ONNX models (opset 17, RGB, NCHW, 0–1). You don’t need separate GPU weights. Hardware acceleration depends on the device and runtime.
- **Check the license before use.** [UltraSharp V2 Lite](https://huggingface.co/Kim2091/UltraSharpV2) is licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which restricts commercial use and requires attribution and share-alike for distributed adaptations. Each model has its own terms.

On macOS, Auto prefers CoreML except for UltraSharp V2 Lite, which defaults to CPU. On Windows and Linux the tested backends are DirectML and CUDA respectively. Nomos8k is not suitable for full-strength random noise.

[Sources and licenses](docs/UPSTREAM.md) · [Validation and release checklist](docs/RELEASE.md) · [Maintainer guide](docs/MAINTAINING.md)
