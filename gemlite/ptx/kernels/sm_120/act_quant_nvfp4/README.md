# NVFP4 activation quantization on SM120

[manifest.json](manifest.json) selects one module for each FP16 or BF16 activation shape.
All three derive from the same GemLite Triton exports. They pack E2M1 pairs and write an E4M3 scale per 16 values.

| Module | Implementation |
|---|---|
| [act_quant_1x1024.ptx](act_quant_1x1024.ptx) | Original export tile. Adapts the pack launch between 64 and 256 threads and reduces maxima per block. Default when tuning is off. |
| [act_quant_1x512.ptx](act_quant_1x512.ptx) | Uses 64-thread blocks for pack and reduction. Small fused decode holds two fragments per lane. |
| [act_quant_1x2048.ptx](act_quant_1x2048.ptx) | Uses 256-thread blocks, streaming vector loads and one maximum update per warp. |

Each module has 56 entry points covering input type, fused activation, contiguous and padded rows, and single-block decode.
The exact key is `M x input_stride x K x mode x dynamic x fused_alpha x aligned16`.
See [runtime timing](../../../README.md#autotuning) and [export instructions](../../../README.md#reproduce-nvfp4-activation-ptx).

The bundled winners were measured on three RTX PRO 6000 GPUs with BF16 inputs and 16 independent calls per graph.
Each listed winner beat the runner-up by at least 1.5% on each GPU across 15 interleaved samples.
