# Five-model candidate — private evaluation only

No release tag, public URLs or distribution approval. The local bundle contains five single-file FP32 ONNX models, a local manifest with empty URLs, notices, a source-run inventory and SHA256SUMS. The ONNX bytes are unchanged. The updated macOS defaults have been checked by the CLI, not by a new hosted build.

## Verification record

All five passed hosted CPU checks on Linux, Windows and macOS. Windows GTX 1650 Ti (DirectML) and Linux RTX 3090 (CUDA) profiles showed GPU provider execution for all five. Only Lite also recorded CPU nodes on those machines. Windows CUDA was not tested successfully.

- [Real-ESRGAN x2plus, x4plus and Anime 6B](https://github.com/RUBisco0211/resup-models/actions/runs/50638434073): CoreML with partial CPU execution on M2. The previous x2plus initialization failure did not recur. Keep even input padding.
- [Nomos8k](https://github.com/RUBisco0211/resup-models/actions/runs/50710170394): CoreML without ORT CPU fallback. Photograph parity MAE 2.53e-7, maximum error 1.26e-5. Full-amplitude noise produced extreme finite values in both the reference and export; this is a known limitation.
- [UltraSharp Lite](https://github.com/RUBisco0211/resup-models/actions/runs/50702320819): unmodified author file. Use CPU on macOS due to poor M2 CoreML performance.

CoreML profiles do not establish GPU or Neural Engine use. These were single-tile smoke tests, not a general performance or image-quality guarantee.

## Before publication

- [ ] Resolve each model's [distribution terms](UPSTREAM.md). Exclude any model without written clearance. Replace private-only notices only after review.
- [ ] Check multi-tile seams, alpha, odd image dimensions and real photos in ResUp.
- [ ] Build the exact approved selection together with provenance enabled. The three existing runs are not a single promotable artifact. Retest the new candidate and record its fingerprint.
- [ ] Require independent environment approval. Confirm a fresh version, tag target, all release assets, attestations, notices and versioned download URLs before manual publication.
