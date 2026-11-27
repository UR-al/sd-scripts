# LoRA Post-Hoc EMA

`python -m networks.lora_post_hoc_ema a.safetensors b.safetensors c.safetensors --no_sort --beta 0.95 --output_file ema.safetensors`

Use checkpoints from **one training run**, with corresponding factor coordinates, identical keys/shapes and fixed alpha.
This tool averages the stored plain LoRA parameters, as an ordinary training-time parameter EMA would. It does **not**
average the effective `up @ down` updates, and is unsuitable for combining independently trained or reparameterized adapters.

- Without `--no_sort`, checkpoints are ordered by modification time. With it, the given order is used.
- `--beta2` interpolates decay from `--beta` to `--beta2` over the updates. The default is a fixed decay of 0.95.
- `--sigma_rel` selects Power Function EMA and overrides beta/beta2. Its supported range is `(0, 1/sqrt(12)]`.
  The first checkpoint counts as time 1; later checkpoints start at time 2. Checkpoints are assumed to be equally spaced.
- Merging uses fp32 accumulators; output tensors retain the first checkpoint's dtypes and the last checkpoint's metadata.
  Hashes are recalculated and `ss_post_hoc_ema` records the operation. Output must differ from all input files.
- **LoKr and DoRA are refused**, including fp32 `dora_scale` and PEFT magnitude-vector keys. Averaging Kronecker factors
  does not average their product; DoRA additionally depends on base weights and normalization. Other unrecognized adapter
  formats are refused too. Supported plain factor names are `lora_down/lora_up`, `lora_A/lora_B`, and `down/up`, with optional
  `.weight` suffixes and scalar `.alpha` values. Ordinary linear and down-kernel/1x1-up convolution pairs are supported.

All inputs are validated before publishing the output. The script does not load a base model or use the GPU.

## QR rank resizing

`python -m networks.resize_lora --model input.safetensors --save_to resized.safetensors --new_rank 32 --svd_method qr --device cpu`

The default `--svd_method merged` keeps the fork's existing merged-matrix SVD and `--svd_lowrank_niter=2` behavior.
`qr` computes exact SVD via QR of the up factor without materializing the full update. Rank increases add zero up columns
and orthonormal nonzero down rows for subsequent training; requested ranks are limited by the available input dimension.
`--svd_lowrank_niter` is ignored with `qr`. The fork's dtype-preserving LoRA readers/writers remain in use.
