# ResUp Models

ONNX model catalog and build pipeline for [ResUp](https://github.com/RUBisco0211/resup), a desktop image upscaler.

## Models

| Model | Scale | Best suited for | Architecture | License |
| --- | ---: | --- | --- | --- |
| [Real-ESRGAN x2plus](models/2x-realesrgan-x2plus.yaml) | 2× | Photos that need a modest enlargement | RRDBNet (23 blocks) | [BSD-3-Clause](licenses/Real-ESRGAN.txt) |
| [Real-ESRGAN x4plus](models/4x-realesrgan-x4plus.yaml) | 4× | General-purpose photo restoration | RRDBNet (23 blocks) | [BSD-3-Clause](licenses/Real-ESRGAN.txt) |
| [Real-ESRGAN x4plus Anime 6B](models/4x-realesrgan-x4plus-anime-6b.yaml) | 4× | Anime, illustrations and clean line art | RRDBNet (6 blocks) | [BSD-3-Clause](licenses/Real-ESRGAN.txt) |
| [Nomos8k SPAN otf_strong](models/4x-nomos8k-span.yaml) | 4× | Photos with heavy noise or compression artifacts | SPAN | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [UltraSharp V2 Lite](models/4x-ultrasharp-v2-lite.yaml) | 4× | Crisp edges and fine textures | RealPLKSR | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial) |

All models are single-file FP32 ONNX (opset 17, RGB, NCHW, 0–1). On macOS, ResUp defaults to CoreML except for UltraSharp V2 Lite, which runs on CPU.

## Credits and sources

- **Real-ESRGAN** — [Xintao Wang](https://github.com/xinntao/Real-ESRGAN) et al.: [x2plus v0.2.1](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.1), [x4plus v0.1.0](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.1.0), and [x4plus Anime 6B v0.2.2.4](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.2.4) ([BSD-3-Clause](licenses/Real-ESRGAN.txt)).
- **Nomos8k SPAN otf_strong** — Helaman, listed by [Phhofm / Phips](https://github.com/Phhofm/models) and [OpenModelDB](https://openmodeldb.info/models/4x-Nomos8k-span-otf-strong) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- **UltraSharp V2 Lite** — [Kim2091](https://huggingface.co/Kim2091/UltraSharpV2/blob/0d73a3fcc798ad4bc612db25bd30c18680265809/4x-UltraSharpV2_Lite_fp32_op17.onnx), original author ONNX ([CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)).

## Build pipeline

The [build workflow](.github/workflows/build.yml) verifies each upstream file's SHA-256 against its recipe in [models/](models/), exports PyTorch checkpoints to FP32 ONNX via [scripts/inference.py](scripts/inference.py) (or keeps the author's ONNX file for UltraSharp V2 Lite), and validates outputs with ONNX Runtime across Linux, macOS, and Windows before generating `manifest.json` and `SHA256SUMS`.

## License

The scripts, workflows, and configuration in this repository are licensed under the [MIT License](LICENSE). Model weights remain under their respective upstream licenses; see [docs/UPSTREAM.md](docs/UPSTREAM.md) for details.

[Upstream notices](docs/UPSTREAM.md) · [Maintainer guide](docs/MAINTAINING.md)
