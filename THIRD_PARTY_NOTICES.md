# Third-Party Notices

This repository (`AIToolkit-AppleSilicon-Optimized`) is licensed under the **Apache License 2.0** ([LICENSE](LICENSE)). Original permissive notices for adapted third-party portions remain in force below:

| Upstream / Authors | Use in this repository | License / Notice |
| :--- | :--- | :--- |
| [Cider / Mininglamp contributors](https://github.com/Mininglamp-AI/cider) | Adapted Metal 4.1 INT8 GEMM helpers and dequantization epilogues in `_patches/int8_ext/int8_gemm.mm` | [MIT](third_party/cider-MIT.txt) |
| [mtlflashattn / Paweł Mazurkiewicz](https://github.com/pawel-mazurkiewicz/mtlflashattn) | Forward Metal 4.1 MPP FlashAttention tile structure adapted in `_patches/mfa4_ext/flash_train.mm` | [MIT](third_party/mtlflashattn-MIT.txt) |
| [FastVideo / hao-ai-lab](https://github.com/hao-ai-lab/FastVideo) | Algorithm & 64-token VSA interface reference for `_patches/h3_vsa_ext/vsa_train.mm` (no FastVideo CUDA/Triton source bundled) | Apache-2.0 |
| [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) | Host training framework (not bundled; drop-in extension only) | MIT |
