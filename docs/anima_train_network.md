# LoRA Training Guide for Anima using `anima_train_network.py` / `anima_train_network.py` を用いたAnima モデルのLoRA学習ガイド

This document explains how to train LoRA (Low-Rank Adaptation) models for Anima using `anima_train_network.py` in the `sd-scripts` repository.

<details>
<summary>日本語</summary>

このドキュメントでは、`sd-scripts`リポジトリに含まれる`anima_train_network.py`を使用して、Anima モデルに対するLoRA (Low-Rank Adaptation) モデルを学習する基本的な手順について解説します。

</details>

## 1. Introduction / はじめに

`anima_train_network.py` trains additional networks such as LoRA for Anima models. Anima adopts a DiT (Diffusion Transformer) architecture based on the MiniTrainDIT design with Rectified Flow training. It uses a Qwen3-0.6B text encoder, an LLM Adapter (6-layer transformer bridge from Qwen3 to T5-compatible space), and a Qwen-Image VAE (16-channel, 8x spatial downscale). 

Qwen-Image VAE and Qwen-Image VAE have same architecture, but [official Anima weight is named for Qwen-Image VAE](https://huggingface.co/circlestone-labs/Anima/tree/main/split_files/vae).

This guide assumes you already understand the basics of LoRA training. For common usage and options, see the [train_network.py guide](train_network.md). Some parameters are similar to those in [`sd3_train_network.py`](sd3_train_network.md) and [`flux_train_network.py`](flux_train_network.md).

**Prerequisites:**

* The `sd-scripts` repository has been cloned and the Python environment is ready.
* A training dataset has been prepared. See the [Dataset Configuration Guide](./config_README-en.md).
* Anima model files for training are available.

<details>
<summary>日本語</summary>

`anima_train_network.py`は、Anima モデルに対してLoRAなどの追加ネットワークを学習させるためのスクリプトです。AnimaはMiniTrainDIT設計に基づくDiT (Diffusion Transformer) アーキテクチャを採用しており、Rectified Flow学習を使用します。テキストエンコーダーとしてQwen3-0.6B、LLM Adapter (Qwen3からT5互換空間への6層Transformerブリッジ)、およびQwen-Image VAE (16チャンネル、8倍空間ダウンスケール) を使用します。

Qwen-Image VAEとQwen-Image VAEは同じアーキテクチャですが、[Anima公式の重みはQwen-Image VAE用](https://huggingface.co/circlestone-labs/Anima/tree/main/split_files/vae)のようです。

このガイドは、基本的なLoRA学習の手順を理解しているユーザーを対象としています。基本的な使い方や共通のオプションについては、[`train_network.py`のガイド](train_network.md)を参照してください。また一部のパラメータは [`sd3_train_network.py`](sd3_train_network.md) や [`flux_train_network.py`](flux_train_network.md) と同様のものがあるため、そちらも参考にしてください。

**前提条件:**

* `sd-scripts`リポジトリのクローンとPython環境のセットアップが完了していること。
* 学習用データセットの準備が完了していること。（データセットの準備については[データセット設定ガイド](./config_README-en.md)を参照してください）
* 学習対象のAnimaモデルファイルが準備できていること。
</details>

## 2. Differences from `train_network.py` / `train_network.py` との違い

`anima_train_network.py` is based on `train_network.py` but modified for Anima. Main differences are:

* **Target models:** Anima DiT models.
* **Model structure:** Uses a MiniTrainDIT (Transformer based) instead of U-Net. Employs a single text encoder (Qwen3-0.6B), an LLM Adapter that bridges Qwen3 embeddings to T5-compatible cross-attention space, and a Qwen-Image VAE (16-channel latent space with 8x spatial downscale).
* **Arguments:** Uses the common `--pretrained_model_name_or_path` for the DiT model path, `--qwen3` for the Qwen3 text encoder, and `--vae` for the Qwen-Image VAE. The LLM adapter and T5 tokenizer can be specified separately with `--llm_adapter_path` and `--t5_tokenizer_path`.
* **Incompatible arguments:** Stable Diffusion v1/v2 options such as `--v2`, `--v_parameterization` and `--clip_skip` are not used. `--fp8_base` is not supported.
* **Timestep sampling:** Uses the same `--timestep_sampling` options as FLUX training (`sigma`, `uniform`, `sigmoid`, `shift`, `flux_shift`).
* **LoRA:** Uses regex-based module selection and per-module rank/learning rate control (`network_reg_dims`, `network_reg_lrs`) instead of per-component arguments. Module exclusion/inclusion is controlled by `exclude_patterns` and `include_patterns`.

<details>
<summary>日本語</summary>

`anima_train_network.py`は`train_network.py`をベースに、Anima モデルに対応するための変更が加えられています。主な違いは以下の通りです。

* **対象モデル:** Anima DiTモデルを対象とします。
* **モデル構造:** U-Netの代わりにMiniTrainDIT (Transformerベース) を使用します。テキストエンコーダーとしてQwen3-0.6B、Qwen3埋め込みをT5互換のクロスアテンション空間に変換するLLM Adapter、およびQwen-Image VAE (16チャンネル潜在空間、8倍空間ダウンスケール) を使用します。
* **引数:** DiTモデルのパスには共通引数`--pretrained_model_name_or_path`を、Qwen3テキストエンコーダーには`--qwen3`を、Qwen-Image VAEには`--vae`を使用します。LLM AdapterとT5トークナイザーはそれぞれ`--llm_adapter_path`、`--t5_tokenizer_path`で個別に指定できます。
* **一部引数の非互換性:** Stable Diffusion v1/v2向けの引数（例: `--v2`, `--v_parameterization`, `--clip_skip`）は使用されません。`--fp8_base`はサポートされていません。
* **タイムステップサンプリング:** FLUX学習と同じ`--timestep_sampling`オプション（`sigma`、`uniform`、`sigmoid`、`shift`、`flux_shift`）を使用します。
* **LoRA:** コンポーネント別の引数の代わりに、正規表現ベースのモジュール選択とモジュール単位のランク/学習率制御（`network_reg_dims`、`network_reg_lrs`）を使用します。モジュールの除外/包含は`exclude_patterns`と`include_patterns`で制御します。
</details>

## 3. Preparation / 準備

The following files are required before starting training:

1. **Training script:** `anima_train_network.py`
2. **Anima DiT model file:** `.safetensors` file for the base DiT model.
3. **Qwen3-0.6B text encoder:** Either a HuggingFace model directory, or a single `.safetensors` file (uses the bundled config files in `configs/qwen3_06b/`).
4. **Qwen-Image VAE model file:** `.safetensors` or `.pth` file for the VAE.
5. **LLM Adapter model file (optional):** `.safetensors` file. If not provided separately, the adapter is loaded from the DiT file if the key `llm_adapter.out_proj.weight` exists.
6. **T5 Tokenizer (optional):** If not specified, uses the bundled tokenizer at `configs/t5_old/`.
7. **Dataset definition file (.toml):** Dataset settings in TOML format. (See the [Dataset Configuration Guide](./config_README-en.md).) In this document we use `my_anima_dataset_config.toml` as an example.

Model files can be obtained from the [Anima HuggingFace repository](https://huggingface.co/circlestone-labs/Anima).

**Notes:**
* The T5 tokenizer only needs the tokenizer files (not the T5 model weights). It uses the vocabulary from `google/t5-v1_1-xxl`.

<details>
<summary>日本語</summary>

学習を開始する前に、以下のファイルが必要です。

1. **学習スクリプト:** `anima_train_network.py`
2. **Anima DiTモデルファイル:** ベースとなるDiTモデルの`.safetensors`ファイル。
3. **Qwen3-0.6Bテキストエンコーダー:** HuggingFaceモデルディレクトリまたは単体の`.safetensors`ファイル（バンドル版の`configs/qwen3_06b/`の設定ファイルが使用されます）。
4. **Qwen-Image VAEモデルファイル:** VAEの`.safetensors`または`.pth`ファイル。
5. **LLM Adapterモデルファイル（オプション）:** `.safetensors`ファイル。個別に指定しない場合、DiTファイル内に`llm_adapter.out_proj.weight`キーが存在すればそこから読み込まれます。
6. **T5トークナイザー（オプション）:** 指定しない場合、`configs/t5_old/`のバンドル版トークナイザーを使用します。
7. **データセット定義ファイル (.toml):** 学習データセットの設定を記述したTOML形式のファイル。（詳細は[データセット設定ガイド](./config_README-en.md)を参照してください）。例として`my_anima_dataset_config.toml`を使用します。

モデルファイルは[HuggingFaceのAnimaリポジトリ](https://huggingface.co/circlestone-labs/Anima)から入手できます。

**注意:**
* T5トークナイザーを別途指定する場合、トークナイザーファイルのみ必要です（T5モデルの重みは不要）。`google/t5-v1_1-xxl`の語彙を使用します。
</details>

## 4. Running the Training / 学習の実行

Execute `anima_train_network.py` from the terminal to start training. The overall command-line format is the same as `train_network.py`, but Anima specific options must be supplied.

Example command:

```bash
accelerate launch --num_cpu_threads_per_process 1 anima_train_network.py \
  --pretrained_model_name_or_path="<path to Anima DiT model>" \
  --qwen3="<path to Qwen3-0.6B model or directory>" \
  --vae="<path to Qwen-Image VAE model>" \
  --dataset_config="my_anima_dataset_config.toml" \
  --output_dir="<output directory>" \
  --output_name="my_anima_lora" \
  --save_model_as=safetensors \
  --network_module=networks.lora_anima \
  --network_dim=8 \
  --learning_rate=1e-4 \
  --optimizer_type="AdamW8bit" \
  --lr_scheduler="constant" \
  --timestep_sampling="sigmoid" \
  --discrete_flow_shift=1.0 \
  --max_train_epochs=10 \
  --save_every_n_epochs=1 \
  --mixed_precision="bf16" \
  --gradient_checkpointing \
  --cache_latents \
  --cache_text_encoder_outputs \
  --vae_chunk_size=64 \
  --vae_disable_cache
```

*(Write the command on one line or use `\` or `^` for line breaks.)*

The learning rate of `1e-4` is just an example. Adjust it according to your dataset and objectives. This value is for `alpha=1.0` (default). If increasing `--network_alpha`, consider lowering the learning rate.

If loss becomes NaN, ensure you are using PyTorch version 2.5 or higher.

**Note:** `--vae_chunk_size` and `--vae_disable_cache` are custom options in this repository to reduce memory usage of the Qwen-Image VAE.

`--qwen_image_vae_2d` optionally uses an image-only 2D implementation with the same Qwen-Image VAE weights.
The default remains the 3D VAE. It supports spatial chunking and `--anima_sample_like_inference`'s fp32 latent
unnormalization. Temporal inputs with more than one frame and VAE tiling are not supported by the 2D implementation.

Use `--show_timesteps console` (or `image`) to preview timestep sampling and loss weighting on CPU without loading
DiT, TE, or VAE. `--show_timesteps_resolution H,W` controls resolution-dependent sampling, and
`--show_timesteps_epoch N` includes the fork's `scale_resume` stage. `--show_timesteps_samples` defaults to 100000.
The preview uses the fork's presets, adaptive sampler, noising function and min-SNR loss weighting. Preview sampling
always uses float32 on CPU, regardless of mixed precision, to support Beta sampling and avoid histogram quantization
artifacts; training precision is unchanged. Adaptive previews use zero latents and either the initial sampler or its local JSON state under
`--resume`; they do not predict future learned distributions. iLECO/ADDifT and TSM grouped routing are explicitly
rejected by this preview because they require separate sampling paths or a routing plan.

<details>
<summary>日本語</summary>

学習は、ターミナルから`anima_train_network.py`を実行することで開始します。基本的なコマンドラインの構造は`train_network.py`と同様ですが、Anima特有の引数を指定する必要があります。

コマンドラインの例は英語のドキュメントを参照してください。

※実際には1行で書くか、適切な改行文字（`\` または `^`）を使用してください。

学習率1e-4はあくまで一例です。データセットや目的に応じて適切に調整してください。またこの値はalpha=1.0（デフォルト）での値です。`--network_alpha`を増やす場合は学習率を下げることを検討してください。

lossがNaNになる場合は、PyTorchのバージョンが2.5以上であることを確認してください。

注意: `--vae_chunk_size`および`--vae_disable_cache`は当リポジトリ独自のオプションで、Qwen-Image VAEのメモリ使用量を削減するために使用します。

</details>

### 4.1. Explanation of Key Options / 主要なコマンドライン引数の解説

Besides the arguments explained in the [train_network.py guide](train_network.md), specify the following Anima specific options. For shared options (`--output_dir`, `--output_name`, `--network_module`, etc.), see that guide.

#### Model Options [Required] / モデル関連 [必須]

* `--pretrained_model_name_or_path="<path to Anima DiT model>"` **[Required]**
  - Path to the Anima DiT model `.safetensors` file. The model config (channels, blocks, heads) is auto-detected from the state dict. ComfyUI format with `net.` prefix is supported.
* `--qwen3="<path to Qwen3-0.6B model>"` **[Required]**
  - Path to the Qwen3-0.6B text encoder. Can be a HuggingFace model directory or a single `.safetensors` file. The text encoder is always frozen during training.
* `--vae="<path to Qwen-Image VAE model>"` **[Required]**
  - Path to the Qwen-Image VAE model `.safetensors` or `.pth` file. Fixed config: `dim=96, z_dim=16`.

#### Model Options [Optional] / モデル関連 [オプション]

* `--llm_adapter_path="<path to LLM adapter>"` *[Optional]*
  - Path to a separate LLM adapter weights file. If omitted, the adapter is loaded from the DiT file when the key `llm_adapter.out_proj.weight` exists.
* `--t5_tokenizer_path="<path to T5 tokenizer>"` *[Optional]*
  - Path to the T5 tokenizer directory. If omitted, uses the bundled config at `configs/t5_old/`.

#### Anima Training Parameters / Anima 学習パラメータ

* `--timestep_sampling=<choice>`
  - Timestep sampling method. Choose from `sigma`, `uniform`, `sigmoid` (default), `shift`, `flux_shift`. Same options as FLUX training. See the [flux_train_network.py guide](flux_train_network.md) for details on each method.
* `--discrete_flow_shift=<float>`
  - Shift for the timestep distribution in Rectified Flow training. Default `1.0`. This value is used when `--timestep_sampling` is set to **`shift`**. The shift formula is `t_shifted = (t * shift) / (1 + (shift - 1) * t)`.
* `--sigmoid_scale=<float>`
  - Scale factor when `--timestep_sampling` is set to `sigmoid`, `shift`, or `flux_shift`. Default `1.0`.
* `--qwen3_max_token_length=<integer>`
  - Maximum token length for the Qwen3 tokenizer. Default `512`.
* `--t5_max_token_length=<integer>`
  - Maximum token length for the T5 tokenizer. Default `512`.
* `--attn_mode=<choice>`
  - Attention implementation to use. Choose from `torch` (default), `xformers`, `flash`, `sageattn`. `xformers` requires `--split_attn`. `sageattn` does not support training (inference only). This option overrides `--xformers`.
* `--split_attn`
  - Split attention computation to reduce memory usage. Required when using `--attn_mode xformers`.
  
#### Component-wise Learning Rates / コンポーネント別学習率

These options set separate learning rates for each component of the Anima model. They are primarily used for full fine-tuning. Set to `0` to freeze a component:

* `--self_attn_lr=<float>` - Learning rate for self-attention layers. Default: same as `--learning_rate`.
* `--cross_attn_lr=<float>` - Learning rate for cross-attention layers. Default: same as `--learning_rate`.
* `--mlp_lr=<float>` - Learning rate for MLP layers. Default: same as `--learning_rate`.
* `--mod_lr=<float>` - Learning rate for AdaLN modulation layers. Default: same as `--learning_rate`. Note: modulation layers are not included in LoRA by default.
* `--llm_adapter_lr=<float>` - Learning rate for LLM adapter layers. Default: same as `--learning_rate`.

For LoRA training, use `network_reg_lrs` in `--network_args` instead. See [Section 5.2](#52-regex-based-rank-and-learning-rate-control--正規表現によるランク学習率の制御).

#### Memory and Speed / メモリ・速度関連

* `--blocks_to_swap=<integer>`
  - Number of Transformer blocks to swap between CPU and GPU. More blocks reduce VRAM but slow training. Maximum values depend on model size:
    - 28-block model: max **26** (Anima-Preview)
    - 36-block model: max **34**
    - 20-block model: max **18**
  - Cannot be used with `--cpu_offload_checkpointing` or `--unsloth_offload_checkpointing`.
* `--unsloth_offload_checkpointing`
  - Offload activations to CPU RAM using async non-blocking transfers (faster than `--cpu_offload_checkpointing`). Cannot be combined with `--cpu_offload_checkpointing` or `--blocks_to_swap`.
* `--anima_micro_batch_max_tokens=<integer>` (fork)
  - A dataset batch with more DiT tokens than this (rows x tokens per sample; 512^2 = 1024, 1024^2 = 4096, 1536^2 = 9216, 2048^2 = 16384) runs as even chunks of rows that fit, each with its own forward + backward weighted by rows / batch rows. For the per-sample loss and its per-sample weightings (`loss_weights`, min-SNR, EDM2, masks, FFL, hf, static patch topology, wavelet masking) the gradient and the logged loss are the batch mean's, as one forward of the whole batch; the peak VRAM is one chunk's. Options that couple the rows of one forward see the chunk instead of the batch and are refused with the budget set (`--contrastive_flow_matching`, `--adaptive_timestep_sampling`, `--anchor_snr_weighting`, `--adv_snr_weighting`, a dynamic `--patch_topology_dynamic_weighting`) or warned about (`--antithetic_timestep_sampling`, `--antithetic_noise_pairing`, `--stratified_timestep_sampling`, `--qmc_timestep_sampling`, `--flow_use_ot`: the pairs / strata / OT matching form within each chunk, none in a 1-row chunk; the marginal distributions are unchanged). This lets a multi-resolution dataset use one `batch_size` for every tier: with `batch_size = 8` and 16384, a full-area bucket of the 2048 tier runs 1 row per chunk, 1536 1, 1024 4 and 512 all 8 (smaller aspect-ratio buckets of a tier fit more rows) - the small tiers no longer pay the per-forward host overhead per image. Keep the budget at or below the tokens of your largest single image (2048^2 = 16384): a chunk's activation memory scales with its tokens, so a budget of 20000 let 1536-tier 2-row (18432) and 1024-tier 5-row (~19800) chunks carry 22% more activations than the 2048 image the batch-1 peak was measured with; on Anima 2.9B that raised the 10-step peak from 23.8 to 25.7 GiB and, with allocator fragmentation, hit a 28 GiB cap at step 135. The token count comes from the cached latents or, without `--cache_latents`, from the pixel size. 0 (default) = off.
* `--batch_loss_norm_rows=<integer>` (fork, all network trainers)
  - Scale each micro-step's mean loss by its rows x `gradient_accumulation_steps` / N before backward (accelerate divides every backward by `gradient_accumulation_steps`), so every sample weighs exactly 1/N in the optimizer step however full the bucket batch is. With `bucket_no_upscale` most buckets hold fewer images than `batch_size` (a 725-image 4-tier set: 162 buckets, 184 batches averaging 3.9 rows, 23 of them one row), so plain means would give the samples of a 2-row batch 4x the weight of a full 8-row batch's. N = the number of samples one optimizer step stands for (`batch_size` x `gradient_accumulation_steps` when batches are full): N = 8 with `batch_size = 8`, `gradient_accumulation_steps = 2` reproduces the per-sample weight of batch 1 x accumulation 8 with about the same optimizer steps per epoch - but the step then holds 2..16 rows (two bucket batches), so its gradient magnitude swings with the bucket fill; `--step_rows` below fixes the rows per step instead. The logged losses stay plain means; step_func (Polyak) optimizers receive the scaled value, consistent with the gradient. 0 (default) = off.
* `--step_rows=<integer>` (fork, all network trainers)
  - Make every optimizer step exactly N rows (images x repeats): the shuffled bucket batches are packed consecutively into N-row steps (a batch crossing the step boundary is cut there and its tail opens the next step; the epoch's last step holds the remainder), each bucket batch inside a step is chunked by `--anima_micro_batch_max_tokens` as before, and every row weighs 1/N. That is the step size and per-sample weight of batch 1 x accumulation N however ragged the buckets are, with the same rows per step on every dataset - no retuning of the accumulation when the dataset changes. Steps per epoch = ceil(rows per epoch / N) (725 images, N = 8: 91), used for `--max_train_epochs` and the LR schedule. Requires `gradient_accumulation_steps = 1` (the pack is the step), `--batch_loss_norm_rows` 0 (N is used) and a single process; not with resolution jitter (its batch list is resampled every epoch). A step is several forwards (one per bucket batch or boundary piece), so the row-coupling options listed under `--anima_micro_batch_max_tokens` are refused or warned about in the same way, and the saved metadata records `ss_step_rows` (then `ss_num_batches_per_epoch` counts these steps). What still differs from batch 1 x accumulation N: the N rows come from 2-3 buckets (same tier and aspect ratio, repeats together) instead of N independent draws, and a batch cut at a boundary costs one more forward (about 7% more forwards per epoch on the set above). Keep `train_batch_size` <= N (a larger bucket batch is cut over several steps and the loader holds the whole batch on the device through them; warned at start-up); with `--dataset_class` the rows per epoch are the dataset's `num_train_images` (warned; the end-of-epoch step count check tells whether it matched). Resuming inside an epoch re-reads the skipped steps' batches to keep the data order (bounded by one epoch of loading). The epoch's bucket shuffle now runs before its first batch is fetched (`attach_epoch_value`): before, the first batch of every epoch (one per DataLoader worker) came from the previous epoch's order - one bucket batch duplicated, another missed - which made the steps per epoch move by +-1 under `--step_rows`; every bucket batch is now read exactly once per epoch. 0 (default) = off.
* `--anima_no_checkpoint_max_tokens=<integer>` (fork)
  - With `--gradient_checkpointing`: micro-steps of at most this many DiT tokens (one forward: batch rows x tokens per sample, latent H/2 x W/2; a 512^2 image = 1024 tokens) run without checkpointing (no recompute, activations stay in VRAM); larger ones keep the configured checkpointing. The mode is switched per micro-step. Ignored with `--blocks_to_swap`. 0 (default) = off (every micro-step keeps its checkpointing). Measured on Anima 2.9B, 4-tier buckets batch 1: 1100 (the 512 tier) -3.8% step time for +0.5 GiB.
* `--anima_half_checkpoint_max_tokens=<integer>` (fork)
  - Micro-steps with more tokens than `--anima_no_checkpoint_max_tokens` but at most this many checkpoint only every other Block (half the recompute, about half the activation VRAM of no checkpointing). Must be >= `--anima_no_checkpoint_max_tokens`. 0 (default) = off. The 1024 tier (4096 tokens) did not fit in 32 GB at dim 32.
* `--anima_adaln_hoist` (fork)
  - Compute each checkpointed Block's adaLN modulations once per micro-step outside its checkpoint instead of inside it (the six modulation Linears per Block skip the recompute). Bit-identical results; off by default because it measured +-0 s/step on Anima 2.9B 4-tier batch 1.
* `--anima_ckpt_nograd_merged` (fork; off by default)
  - For `--gradient_checkpointing` without offload. The plain checkpoint (`torch.utils.checkpoint`, non-reentrant) runs a checkpointed Block's forward twice in grad mode plus the backward, and LoKr+DoRA rebuilds every merged weight on both forwards. With this option the first pass runs under `no_grad` on the GPU and the recompute + backward run inside the checkpoint node's backward (`anima_models.NoGradFirstPassCheckpointer`: the Unsloth checkpointer without the CPU copy; the forward's RNG states are replayed and its autocast state re-entered for the recompute), and in that first pass every eligible LoKr module of the Block's attention / MLP Linears reads its merged weight from a tensor that is rebuilt only when the adapter changed - once per optimizer step under gradient accumulation instead of on every call (`library/lycoris_fast.py`, "checkpoint merged-weight cache"). The cache is rebuilt after every `optimizer.step()` (a global optimizer hook: CAME writes through `p.data`, which no version counter sees), at the end of each optimizer step of the training loop, after sample images, and whenever a parameter's version counter or storage changed (`load_state_dict`, a state resume); it is read only inside the checkpoint, never by sampling, validation or un-checkpointed Blocks. The recompute keeps rebuilding with grad (it needs the LoKr gradients) but computes with the cached weight's bits, so its activations are the first pass's. Same math. CPU tests (`tests/test_anima_ckpt_reuse.py`, eager and `aot_eager`, bf16 and fp32 stream): outputs and every LoKr / DoRA gradient bit-identical to the plain checkpoint, the recompute's Block output equal to the first pass's. On the GPU the cache is built by the eager rebuild while a compiled Block graph (`--anima_block_compile`) fuses its own, and the no-grad and grad graphs are compiled separately, so a rounding-level difference from the flag-off run is possible there: measure it, the time and the VRAM with `tests/manual_test_anima_ckpt_reuse_gpu.py` (not measured yet). VRAM: one fp16 / bf16 copy of the cached weights, about 4.69 GiB on Anima 2.9B with every Block checkpointed (2.52B weight elements; the adaLN modulation Linears run outside autocast and are not cached). The cache is allocated once and stays resident for the whole run: sample images, validation and the VAE do not read it, but it is not released for them either (invalidating it only marks it for a rebuild in place), so sampling has that much less VRAM than with the option off. Gradients that are not bit-identical: a tensor that enters every Block from outside the checkpoints gets one gradient per Block from this node - the Block's uses summed first, then the Blocks - where the plain checkpoint sums every use flat. That concerns the timestep embedding (`t_embedder` and what feeds the adaLN modulations) and the text conditioning `crossattn_emb`: the trainer marks the text conditioning `requires_grad_(True)` under gradient checkpointing, and its per-Block sum is taken in that tensor's dtype (fp16 / bf16). Measured on a 4-Block bf16 toy (`tests/test_anima_ckpt_reuse_review.py::test_text_conditioning_gradient_through_many_blocks`): 137 of 256 text-conditioning gradient elements differ, max |difference| 6.1e-5 at max |gradient| 6.9e-3. It only reaches trained weights when something behind those tensors is trained - `llm_adapter` (`train_llm_adapter`, or a LyCORIS preset that includes it), the text encoder (no `--network_train_unet_only` / no cached text encoder outputs), or `t_embedder` (a LyCORIS preset that targets `TimestepEmbedding`: `anima-full-no-excludes`, `anima-inpaint`) - whose gradients then equal the flag-off run's up to that rounding; the trainer logs one warning at start-up for each of these cases (llm_adapter, text encoder, `t_embedder`) and trains on. Measured for `t_embedder` LoKr+DoRA on a 4-Block toy (`tests/test_anima_ckpt_reuse_review2.py::test_t_embedder_gradients_differ_from_the_plain_checkpoint`): its 6 gradient tensors differ by up to 9.5e-3 relative on a bf16 stream and 4.2e-7 with `--anima_stream_fp32` (the per-Block sum is taken in the stream's dtype); the output and the other 204 gradient tensors are bit-identical. The LoKr / DoRA gradients of the Blocks stay bit-identical, and with cached text encoder outputs and no `llm_adapter` training (e.g. `preset=anima-exp` as shipped) nothing changes. Not with `--unsloth_offload_checkpointing`, `--cpu_offload_checkpointing`, `--blocks_to_swap` or `--anima_stock_lycoris` (refused at start-up; LyCORIS's stock LoKr forward never reads the cache, and `lycoris_fast.ckpt_merged_modules` builds none while the fast forward is not installed). Only `anima_train_network.py` applies the option: `anima_train_addift.py` and the dataset-backed iLECO of `anima_train_leco.py` share its parser but not `prepare_anima_runtime`, and log a warning that the option has no effect there (same for `--anima_ckpt_reuse_attn`). Works with or without `--anima_block_compile` (two more graphs per Block dtype regime: the no-grad first pass and the recompute); other adapters than LoKr+DoRA get the no-grad first pass without a cache.
* `--anima_ckpt_reuse_attn` (fork; off by default; needs `--anima_ckpt_nograd_merged` and `--attn_mode flash`)
  - The first pass keeps each checkpointed Block's self-attention output and `softmax_lse`; the recompute returns the stored output instead of running flash-attn's forward kernel again and only calls its backward kernel with the recomputed q, k, v (`library/attention.py` `_FlashReuse`; the same op and arguments as `FlashAttnFunc.backward`). Cross-attention is unchanged. The stored tensors are dropped when the Block's backward has run: ~68 MB per checkpointed Block at 16384 tokens, ~2.5 GiB for 40 Blocks of a 2048-tier micro-step. Only the plain flash call qualifies (no `--split_attn`, no mask, head dim a multiple of 8), and only with a flash-attn that exposes its backward kernel on its own (`flash_attn_interface._wrapped_flash_attn_backward`; 2.8.4 does): without it nothing is stored, the recompute runs the forward kernel as before and the trainer warns at start-up. If the adapter changed between a forward and its backward the recompute also runs the forward kernel as before. CPU tests: bit-identical outputs and gradients on a flash stand-in whose backward reads the stored output; one forward-kernel run less per checkpointed Block and micro-step; the first-pass and recompute graphs trace whole and are shared across the token band. GPU numbers: `tests/manual_test_anima_ckpt_reuse_gpu.py` (not measured yet).
* `--anima_stream_fp32` (fork; off by default)
  - Run the residual stream, adaLN modulation, q / k norms, RoPE, `x_embedder`, `t_embedder` and the final layer in fp32 around the Blocks' attention and MLP Linears, which stay in the training dtype (bf16 or fp16 mixed precision); `llm_adapter` stays too. The noisy latent and the timestep the DiT gets stay fp32, and sample images run in fp32. Expert routing (T-LoRA, TSM) keeps the training dtype, because Forge replays it from `ss_mixed_precision`. Off, the stream is the training dtype, or fp32 from Block 1 when a network's forward on the adaLN Linears returns fp32 (`lokr`, `lora`, `locon`, `loha`, `tsm-lokr`, `abba`, `diag-oft`, `boft`, `glora`, `lora2`, `ia3` on `preset=anima-exp`; not `tsm`, `tlora`, `full`, and nothing on `preset=anima`). Costs 0.36 / 0.50 / 0.64 GiB more for weights on base / 2.9B / 3.8B, plus the checkpointed stream where it was bf16. The saved LoRA records `ss_stream=fp32` and loads the same on either stream. Refused with `--full_bf16`, `--full_fp16`, `--deepspeed` and `--network_train_text_encoder_only`. Whether a LoRA trained this way is better has not been measured on Anima. Off is bit-identical to a build without the option; `tests/test_anima_stream_fp32.py`.
* `--anima_crossattn_like_inference` (fork; off by default)
  - Give the DiT the LLM-adapter context at the length ComfyUI and Forge Neo use: zero-padded to 512 tokens, never cut below the longest caption in the batch (`anima_models.fit_crossattn_like_inference`). Without it every caption reaches the DiT zero-padded to `--t5_max_token_length`, and those zero rows still take cross-attention weight, so training and samples saw a different context than inference. Applies to training and samples; the TE cache is reused as is. With `--anima_block_compile`, contexts longer than 512 share one graph (dynamic length). Not applied to the Anima-3.8B Semantic Connector. The LoRA records `ss_anima_crossattn`. `tests/test_anima_crossattn_like_inference.py`.
* `--anima_sample_like_inference` (fork; off by default; samples only)
  - Step sample images the way ComfyUI's euler with the "simple" scheduler does (Forge Neo the same): ComfyUI's simple sigma table, the latent and the update in fp32, the model fed the latent in its compute dtype and the timestep in fp32, CFG on the denoised predictions, fp32 un-normalisation before the VAE decode, and sample prompts parsed like ComfyUI (only `\(` `\)` are escapes; `(text)` / `(text:w)` emphasis is stripped and warned about, not applied). Measured on an Anima 2.9B LoKr with the same seed: sample vs ComfyUI went from 13-20 dB to 23-26 dB PSNR (same picture), and to about 32 dB with fp16 mixed precision on both sides.
* `--anima_block_compile` (fork; off by default)
  - `torch.compile` every DiT Block's `_forward` with the LyCORIS-adapted Linears inside the graph (`library/anima_block_compile.py`): a micro-step runs ~3 compiled graph calls per Block (forward and backward; under checkpointing also the no-grad forward) instead of ~16 Python module calls and their kernels. Same math; inductor rounds some fused elementwise chains differently (~1 bf16 ulp). Aimed at the host-bound small tiers of a multi-resolution set: on Anima 2.9B the 512 / 1024 micro-steps spend their time in Python and kernel launches (the 640 LyCORIS module calls of a micro-step are ~0.5 s of Python, the launches another ~0.3-0.5 s, the GPU waits), the 2048 tier is GPU-bound and changes little. Measured on a CPU harness (torch 2.7.1, the fork's own Block and LyCORIS fixed paths, 2-Block toy, `tests/test_anima_block_compile.py`): one graph per Block, no graph breaks, outputs and gradients identical to eager for `lokr`+DoRA, `lora`, `tsm` stage 1 / 2, `tsm-lokr`, `loha` (+DoRA), `full`, `tlora`, `abba` (+DoRA), `diag-oft` and `boft` (the compiled backward is traced without the caller's autocast, as eager's backward runs; an earlier build ran every fp32 matmul of the traced backward in bf16: plain LoRA's adaLN-up gradients by a bf16 ulp or two, LoHa's and BOFT's adapter gradients on the attention / MLP layers too); all Blocks share one compiled entry (2 graphs per regime whatever the Block count); kernel launches per Block forward + backward TSM 475 -> 153 (with checkpointing 672 -> 235), LoKr+DoRA 736 -> 77 (980 -> 121). Expected on the GPU (not measured there yet - see "Measuring" below): the 512 / 1024 micro-steps from ~1.1 s to ~0.3-0.7 s, i.e. -20..-35 % on the 4-tier batch 1 x accumulation 8 step of Anima 2.9B (TSM dim 32: ~11 s/step today); nothing on a single-tier 2048 run. The first steps of every expert choice (TSM stage 1: `n_core` of them) and checkpointing regime compile (minutes on Windows; later runs reuse the inductor cache, routed to a per-configuration directory under `TORCHINDUCTOR_CACHE_DIR`). Sample images, validation and mixed-timestep TSM chunks (`batch_size` > 1 rows with different timesteps in one forward; `--step_rows` with batch 1 is unaffected) run eager. Works with `lokr` (+DoRA), `lora`, `loha` (+DoRA), `full`, `tlora`, `abba` (+DoRA), `diag-oft`, `boft`, `tsm` (stage 1 / 2) and `tsm-lokr` (`boft` on Anima needs `network_dim` >= 6, with or without block compile: BOFT takes the largest even block size b <= dim that leaves a power of two in out_dim / b, and the adaLN-LoRA up Linears are 3 x model_channels wide, so their block size is 3 x 2^k: 6, 12, 24, ...). LoHa and ABBA choose between their factored and dense forms by a cost rule on the row count; inside the graphs that choice is made once per Linear at the largest bucket token count per sample (the batch size is not counted; eager decides per call), so where the two differ the compiled result is the same math rounded elsewhere - on CUDA that is nearly every layer for `abba`+DoRA, whose eager path takes the fused dense DoRA form. GoRA / RaLoRA / LoRA² are not covered by the tests; inside the graphs their DoRA form is fixed (factored). Not with `dylora` (a random rank per forward sets the tensor shapes and is replayed in the checkpoint recompute), `--blocks_to_swap`, RamTorch, `--torch_compile` or `--lycoris_stock` (refused at start-up); with `--split_attn` every attention call breaks the graph per row (the slice by the device seqlens tensor is data-dependent; warned at start-up), so keep Anima's default attention (`attn_mode torch`, no split). Needs Triton (`triton-windows` in `requirements.txt`, already used by the elementwise-chain compile).
  - Sub-options: `--anima_block_compile_backend=inductor|aot_eager|eager` (default `inductor`; the others trace without codegen, for debugging, no speed gain), `--anima_block_compile_mode` (`torch.compile(mode=...)`; `reduce-overhead` records CUDA graphs per input shape, untested with the unsloth offload), `--anima_block_compile_dynamic=union|bands|static` (how the token axis of the graphs is marked dynamic: `union` (default) = one band from the smallest to the largest bucket token count, one set of graphs per expert choice and checkpointing regime; `bands` = one band per resolution tier; `static` = no marks, one set of graphs per distinct token count, every bucket compiles once), `--anima_block_compile_band_widen=<float>` (widen each band by this fraction on both sides; a token count outside every band runs a static specialization of its own, logged once), `--anima_block_compile_recompile_limit=<integer>` (`torch._dynamo.config.recompile_limit`, default 128: at least 2 x expert choices x checkpointing regimes (3 with gradient checkpointing) x bands; past it dynamo runs the Blocks eager).
  - Measuring (before adopting - the gain above is an estimate until measured on your card): two interleaved pairs of short runs on the real dataset and config, same `--seed`, `--max_train_steps 16` (24 with `--step_rows`), one run of each pair with `--anima_block_compile` and one without, in A B A B order so a clock or thermal drift hits both. Read s/step from the progress bar over the last 8 steps (the first steps of a compiled run include the compile; the second A finds the inductor cache warm), `CUDA_MEMLOG=4` for the peak (`max_allocated`), and compare the two loss curves: with the same seed they should overlap to bf16 rounding (with `--unsloth_offload_checkpointing` on CUDA eager's checkpointed backward runs under the forward's autocast, the checkpointer being `@custom_bwd`, so eager's fp32 backward math - the adaLN region, LoHa / BOFT adapter math - is bf16-rounded there; with the inductor backend the compiled backward is not, it matches un-checkpointed eager: a bf16-level gap by eager's doing; with `--anima_block_compile_backend aot_eager / eager` it runs under that autocast like eager). Report the pair with the smaller spread; a per-tier view comes from `--anima_micro_batch_max_tokens`'s per-chunk log lines (the small tiers should move, the 2048 tier not).
* `--anima_activation_memory_budget=<float>` (fork; with `--anima_block_compile`, without `--gradient_checkpointing`)
  - `torch._functorch.config.activation_memory_budget`: the fraction (0, 1] of the activations saved for backward that the AOT partitioner may keep; below 1.0 it recomputes the cheapest intermediates (elementwise chains, norms) in backward instead of saving them - a memory knob between no checkpointing and checkpointing, for tiers that do not fit without checkpointing but need not recompute the whole Block (`--anima_no_checkpoint_max_tokens` decides which tiers checkpoint at all). Ignored under gradient checkpointing (the recompute pass could select a different graph, pytorch #166926). No speed gain by itself; what it buys is running a tier without the full recompute (about a quarter of that micro-step's GPU time) where the budget lets it fit. 1.0 (default) = off. Memory per budget value: not measured; start at 0.7 and read `max_allocated`.
* `--anima_ckpt_skip_budget_by_tokens=<table>` (fork; off by default; with `--anima_block_compile`, `--gradient_checkpointing` and Blocks that skip checkpointing; torch >= 2.14)
  - The activation memory budget of the Blocks that skip checkpointing, per micro-step token tier: ascending inclusive token ceilings and a budget in (0, 1], e.g. `1024:1.0,9216:0.7` = 0.7 for 1,025..9,216 tokens (the 1024 and 1536 tiers) and 1.0 (off) for the 512 tier and above 9,216 tokens. Such a Block gets a compiled entry of its own whose forward is traced under `torch.autograd.graph.region_activation_memory_budget` (`library/anima_block_compile.py` `shared_skip_entry`): the AOT partitioner saves fewer of its activations and recomputes the cheap ones in backward. Checkpointed Blocks keep the default partition. The budget is chosen from the tokens of every micro-step, so two tiers with the same skip count can differ.
  - What it is for: a skipped Block is fast because it runs one forward, but it holds its activations until backward, and that VRAM limits how many Blocks a tier can skip (`--anima_ckpt_skip_blocks_by_tokens`). With a budget the same VRAM holds more skipped Blocks, so raise the tier's skip count together with it. Alone it only adds backward work. Leave tiers that already skip every Block (512) and tiers that skip none (2048) at 1.0.
  - Counted on Anima 2.9B LoKr+DoRA with a CPU graph probe (one skipped Block, `--anima_stream_fp32`, saved bytes at budget 1.0 -> 0.7): 571 -> 247 MiB at 4,096 tokens, 1,112 -> 548 MiB at 9,216, 1,871 -> 971 MiB at 16,384. At 0.6..0.9 no matmul and no flash forward is recomputed (elementwise ops and the merged-weight casts are); 0.5 at 16,384 tokens and 0.4 at 4,096 / 9,216 recompute both flash forwards of the Block, hence the start-up warning below 0.6. The speed on a GPU is not measured yet: adopt it only after an A/B on your set (total time, not the median; watch reserved VRAM).
  - Outputs and gradients matched eager bit for bit on the CPU toy (`tests/test_anima_ckpt_skip_budget.py`); with inductor the recomputed chains may round differently (~1 bf16 ulp, as block compile itself). A compile cache of its own. `region_activation_memory_budget` is a torch prototype API.
  - Limits: needs `--anima_block_compile_backend` `inductor` or `aot_eager` and cannot be combined with `--split_attn` (both refused at start-up: the budget needs the whole Block in one graph with a forward / backward split). A budget row whose token range has no Block that skips checkpointing is reported at start-up (it would do nothing). Calls that block compile runs eager get no budget and keep every activation: a mixed-timestep TSM chunk, a mixed-expert routed-lokr chunk (batch > 1), and any call past `--anima_block_compile_recompile_limit` (warned once) - size the skip counts for those runs without the budget.
* `--anima_ckpt_skip_keep_free_gib=<float>` (fork; off by default; with `--gradient_checkpointing` and `--anima_ckpt_skip_blocks_by_tokens` or the N1/N2 token limits; CUDA only)
  - Keep this many GiB of the whole card free: every micro-step the table's skip count is lowered (never raised) until the micro-step's peak fits in what this process has reserved plus what the card has free beyond the margin. The table becomes an upper bound and may be generous, e.g. `1024:all,4096:all,9216:20` with `1.5`.
  - What it is for: a fixed table is tuned for one state of the card. When the desktop or another program takes another GiB, the same table overflows; on Windows the allocator then grows into shared memory with no error and every micro-step takes about twice as long (Anima 2.9B, RTX 5090 32 GB: 3.25 -> 7.9 s at 16,384 tokens once the whole card showed 31.82 of 31.84 GiB used).
  - How the count is found (`library/ckpt_skip_auto.py`): per micro-step token count and skip count the run measures how far the allocated bytes rise above their level at the start of the micro-step. The first visits of a token count go up one Block at a time (0, 1, 2, 3) until two neighbouring steps cost the same, then by the line through the measured counts, never more than double (6, 12, 21 on the 1024 tier). A count measured as not fitting is not chosen again while it does not fit; between the largest count that fits and the smallest that does not, the chord between them picks the next one to try. The largest of a pair's last three rises counts, and a pair measured fewer than three times is taken higher by the widest spread seen. What is allowed is `reserved + free - margin - allocator overhead` (the card minus the other programs), so a pool that grew too far does not raise it. When less than three quarters of the margin is free (another program took memory, or a step went too far), `torch.cuda.empty_cache()` runs and the pool rebuilds at counts that keep the margin; a release that does not help is repeated at doubling intervals (16, 32, ... 1,024 micro-steps), and a smaller dent is left alone.
  - Measured on Anima 2.9B LoKr+DoRA, RTX 5090, 2026-12-19, margin 1.5 with the table above, 120 micro-steps over the 1024 / 1536 / 2048 tiers: 21 Blocks at 4,029 tokens (22 on the first micro-step of an accumulation window) and 8 at 9,163 (the hand-tuned table had 20 and 8), the card never below 1.55 GiB free, no cache release, no slow micro-step, total time 204.0 s against 200.5 s for the fixed table (the walk-up of twelve token counts in a short run; two runs of one setting differed by up to 9 % that day).
  - Limits: every distinct micro-step token count learns on its own, so its first six or seven micro-steps run with fewer Blocks than fit; the first token count of a run has no Block cost to go by, so one of its first steps can overshoot by one Block (the others are checked against the cost per token seen so far); with `--anima_ckpt_nograd_merged` the first visit of each token count checkpoints every Block, so the merged-weight caches of all Blocks are built and kept even for Blocks that no tier checkpoints afterwards (only when the table skips Blocks on every tier); the counts depend on the memory state, so two runs do not skip the same Blocks at the same micro-steps (the gradients are the same, the rounding of compiled Blocks may differ as it does between skip counts); a fixed `--gradient_checkpointing_skip_blocks` alone is not switched (refused at start-up), nor anything under `--blocks_to_swap`. With `ANIMA_CKPT_SKIP_PROBE=1` each record also has `table_k`, `allocated`, `device_free` and `flushes`. Tests: `tests/test_ckpt_skip_auto.py`.
* `--anima_tier_timing` (fork; off by default), `--anima_tier_timing_every=<integer>` (default 50)
  - Time every micro-step's forward + backward (one chunk: a bucket batch, or its `--anima_micro_batch_max_tokens` / `--step_rows` piece) and group the times by resolution tier: the nearest of 512^2 = 1024, 1024^2 = 4096, 1536^2 = 9216, 2048^2 = 16384 DiT tokens per sample on a log scale (a 704x320 bucket of the 512 tier, 880 tokens, counts as 512; the geometric midpoints are the boundaries). On CUDA each span is a pair of CUDA events recorded on the training stream - the GPU-timeline time between them includes the gaps where the GPU waited for the host, which is exactly the host-bound time of the small tiers - and the pairs are read only at a report and only when their end event has completed (`Event.query`, no synchronization; `tier_time/pending` counts the ones still running). On CPU `time.perf_counter`. Every `--anima_tier_timing_every` optimizer steps the window's per-tier count / mean / median go to the tracker as `tier_time/<tier>/count`, `.../mean_ms`, `.../median_ms` (without a tracker: one INFO line), and at the end of every epoch one INFO line gives the epoch's per-tier numbers. Off: one attribute check per micro-step, no events. This is the per-tier view for the `--anima_block_compile` A/B: compare `median_ms` of the 512 and 1024 tiers between the run without and with the flag (the 2048 tier should barely move); the first report of a compiled run contains the compile time of its first micro-steps, so read the second report or later.
* `--cuda_memory_fraction=<float>` (fork; or the `CUDA_MEMORY_FRACTION` environment variable)
  - `torch.cuda.set_per_process_memory_fraction` for the training process: caps what the caching allocator may reserve (the desktop keeps its share of the card). With it, `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.92` lets the allocator free cached blocks before hitting the cap. `--cuda_empty_cache_every_n_steps N` / `--cuda_empty_cache_above_gib G` call `empty_cache` at an optimizer step every N steps / when reserved memory exceeds G GiB. `CUDA_MEMLOG=N` logs allocated / reserved / window peaks / fragmentation / allocator retries every N optimizer steps and after sampling, `save_state` and each epoch; `CUDA_MEMLOG_FILE=<path>` writes those entries as JSON lines instead (N defaults to 50; `CUDA_MEMLOG=0` switches the log off).
* `--cache_text_encoder_outputs`
  - Cache Qwen3 text encoder outputs to reduce VRAM usage. Recommended when not training text encoder LoRA.
* `--cache_text_encoder_outputs_to_disk`
  - Cache text encoder outputs to disk. Auto-enables `--cache_text_encoder_outputs`.
* `--cache_latents`, `--cache_latents_to_disk`
  - Cache Qwen-Image VAE latent outputs.
* `--vae_chunk_size=<integer>`
  - Chunk size for Qwen-Image VAE processing. Reduces VRAM usage at the cost of speed. Default is no chunking.
* `--vae_disable_cache`
  - Disable internal caching in Qwen-Image VAE to reduce VRAM usage.
  
#### Incompatible or Unsupported Options / 非互換・非サポートの引数

* `--v2`, `--v_parameterization`, `--clip_skip` - Options for Stable Diffusion v1/v2 that are not used for Anima training.
* `--fp8_base` - Not supported for Anima. If specified, it will be disabled with a warning.

<details>
<summary>日本語</summary>

[`train_network.py`のガイド](train_network.md)で説明されている引数に加え、以下のAnima特有の引数を指定します。共通の引数については、上記ガイドを参照してください。

#### モデル関連 [必須]

* `--pretrained_model_name_or_path="<path to Anima DiT model>"` **[必須]** - Anima DiTモデルの`.safetensors`ファイルのパスを指定します。モデルの設定はstate dictから自動検出されます。`net.`プレフィックス付きのComfyUIフォーマットもサポートしています。
* `--qwen3="<path to Qwen3-0.6B model>"` **[必須]** - Qwen3-0.6Bテキストエンコーダーのパスを指定します。HuggingFaceモデルディレクトリまたは単体の`.safetensors`ファイルが使用できます。
* `--vae="<path to Qwen-Image VAE model>"` **[必須]** - Qwen-Image VAEモデルのパスを指定します。

#### モデル関連 [オプション]

* `--llm_adapter_path="<path to LLM adapter>"` *[オプション]* - 個別のLLM Adapterの重みファイルのパス。
* `--t5_tokenizer_path="<path to T5 tokenizer>"` *[オプション]* - T5トークナイザーディレクトリのパス。

#### Anima 学習パラメータ

* `--timestep_sampling` - タイムステップのサンプリング方法。`sigma`、`uniform`、`sigmoid`（デフォルト）、`shift`、`flux_shift`から選択。FLUX学習と同じオプションです。各方法の詳細は[flux_train_network.pyのガイド](flux_train_network.md)を参照してください。
* `--discrete_flow_shift` - Rectified Flow学習のタイムステップ分布シフト。デフォルト`1.0`。`--timestep_sampling`が`shift`の場合に使用されます。
* `--sigmoid_scale` - `sigmoid`、`shift`、`flux_shift`タイムステップサンプリングのスケール係数。デフォルト`1.0`。
* `--qwen3_max_token_length` - Qwen3トークナイザーの最大トークン長。デフォルト`512`。
* `--t5_max_token_length` - T5トークナイザーの最大トークン長。デフォルト`512`。
* `--attn_mode` - 使用するAttentionの実装。`torch`（デフォルト）、`xformers`、`flash`、`sageattn`から選択。`xformers`は`--split_attn`の指定が必要です。`sageattn`はトレーニングをサポートしていません（推論のみ）。
* `--split_attn` - メモリ使用量を減らすためにattention時にバッチを分割します。`--attn_mode xformers`使用時に必要です。

#### コンポーネント別学習率

これらのオプションは、Animaモデルの各コンポーネントに個別の学習率を設定します。主にフルファインチューニング用です。`0`に設定するとそのコンポーネントをフリーズします：

* `--self_attn_lr` - Self-attention層の学習率。
* `--cross_attn_lr` - Cross-attention層の学習率。
* `--mlp_lr` - MLP層の学習率。
* `--mod_lr` - AdaLNモジュレーション層の学習率。モジュレーション層はデフォルトではLoRAに含まれません。
* `--llm_adapter_lr` - LLM Adapter層の学習率。

LoRA学習の場合は、`--network_args`の`network_reg_lrs`を使用してください。[セクション5.2](#52-regex-based-rank-and-learning-rate-control--正規表現によるランク学習率の制御)を参照。

#### メモリ・速度関連

* `--blocks_to_swap` - TransformerブロックをCPUとGPUでスワップしてVRAMを節約。`--cpu_offload_checkpointing`および`--unsloth_offload_checkpointing`とは併用できません。
* `--unsloth_offload_checkpointing` - 非同期転送でアクティベーションをCPU RAMにオフロード。`--cpu_offload_checkpointing`および`--blocks_to_swap`とは併用できません。
* `--anima_micro_batch_max_tokens`（フォーク） - DiTトークン数（行数 x サンプルあたりトークン）がこの値を超えるバッチを、収まる行数のチャンクに分けて forward + backward（損失は 行数/バッチ行数 で加重）。サンプルごとの損失とその重み付けについては勾配・ログ損失はバッチ全体を一度に流した場合と同一、VRAM ピークはチャンク1つ分。1 回の forward 内で行同士を結び付けるオプションは拒否（`--contrastive_flow_matching`、`--adaptive_timestep_sampling`、`--anchor_snr_weighting`、`--adv_snr_weighting`、動的 `--patch_topology_dynamic_weighting`）または警告（antithetic / stratified / QMC サンプリング、`--antithetic_noise_pairing`、`--flow_use_ot`: チャンク内でペア・層化・OT 対応付け）。多解像度データセットで全段 `batch_size` を揃えられる（例: 8 と 16384 → 各段の最大面積バケットで 2048・1536 は 1 行ずつ、1024 は 4、512 は 8 行まとめて。小さいバケットはもっと多くの行）。予算は最大の 1 枚のトークン数（2048^2 = 16384）以下に: チャンクのアクティベーションはトークン数に比例し、20000 では 1536 の 2 行（18432）などが 2048 1 枚より 22% 多く、Anima 2.9B でピーク 23.8 → 25.7 GiB となり 28 GiB 上限で OOM した。トークン数はキャッシュ済み latents か、なければ画素サイズから。0（デフォルト）= 無効。
* `--batch_loss_norm_rows`（フォーク、全 network trainer） - 各マイクロステップの平均損失に 行数 x `gradient_accumulation_steps` / N を掛けて backward（accelerate が backward を累積数で割るぶんを相殺）。バケットが埋まらない（`bucket_no_upscale`）データセットでも全サンプルの重みをオプティマイザステップあたり正確に 1/N に揃える。N = 1 ステップが代表するサンプル数（バッチが埋まっていれば `batch_size` x `gradient_accumulation_steps`）: `batch_size = 8`、累積 2 で N = 8 にするとバッチ1×累積8 と同じ重み・ほぼ同じステップ数（ただし 1 ステップの行数は 2〜16 で揺れる。行数を固定するなら下の `--step_rows`）。ログの損失は素の平均のまま、step_func 系オプティマイザには勾配と同じスケールの値を渡す。0（デフォルト）= 無効。
* `--step_rows`（フォーク、全 network trainer） - オプティマイザステップを正確に N 行（画像 x 繰り返し）にする。シャッフル済みのバケットバッチを順に詰めて N 行ごとに 1 ステップ（境界をまたぐバッチはそこで切り、残りが次のステップの先頭になる。エポック最後のステップは余り）。ステップ内の各バッチは従来どおり `--anima_micro_batch_max_tokens` でチャンク化、全行の重みは 1/N。バケットがどう欠けていてもバッチ1×累積N と同じステップ大きさ・サンプル重みになり、データセットが変わっても累積の調整が要らない。エポックあたりステップ数 = ceil(行数 / N)（725 枚、N = 8 → 91）で `--max_train_epochs` と LR スケジュールを計算。`gradient_accumulation_steps = 1`、`--batch_loss_norm_rows` 0、単一プロセスが必要。解像度ジッターとは併用不可。1 ステップが複数 forward になるため、`--anima_micro_batch_max_tokens` の項にある行結合オプションは同様に拒否・警告され、メタデータに `ss_step_rows` が記録される（その場合 `ss_num_batches_per_epoch` はこのステップ数）。バッチ1×累積N と残る違い: N 行が 2〜3 バケット（同じ段・同じ縦横比、繰り返しが同居）から来ること、境界で切ったバッチの forward が 1 回増えること。`train_batch_size` は N 以下に（それより大きいバケットバッチは複数ステップに切られ、ローダーがその間バッチ全体をデバイスに保持する。起動時に警告）。`--dataset_class` ではエポックの行数をデータセットの `num_train_images` から取る（警告。エポック末のステップ数チェックで一致を確認）。エポック途中からの再開は、順序を保つためスキップするステップのバッチを読み直す（最大 1 エポック分）。エポックのバケットシャッフルは最初のバッチを取り出す前に行われるようになった（`attach_epoch_value`。以前は各エポックの最初のバッチ（ワーカーごとに 1 つ）が前エポックの順序で読まれ、1 バッチが重複・1 バッチが欠け、`--step_rows` ではエポックあたりのステップ数が ±1 ずれていた）。0（デフォルト）= 無効。
* `--anima_no_checkpoint_max_tokens`（フォーク） - `--gradient_checkpointing`時、マイクロステップの DiT トークン数（1 forward = 行数 x サンプルあたりトークン、latent H/2 x W/2、512^2画像 = 1024）がこの値以下ならチェックポイントなしで実行（再計算なし）。それより大きいものは設定どおり。`--blocks_to_swap`時は無視。0（デフォルト）= 無効（すべてのマイクロステップが設定どおりチェックポイント）。
* `--anima_half_checkpoint_max_tokens`（フォーク） - 上の値より大きくこの値以下のマイクロステップは1つおきのBlockのみチェックポイント。`--anima_no_checkpoint_max_tokens`以上が必要。0（デフォルト）= 無効。
* `--anima_adaln_hoist`（フォーク） - チェックポイントされた各BlockのadaLN変調をチェックポイントの外で1回だけ計算（結果はビット同一）。デフォルトは無効（速度差が測定できなかったため）。
* `--anima_ckpt_nograd_merged`（フォーク、デフォルト無効） - オフロードなしの `--gradient_checkpointing` 用。通常のチェックポイントは Block の forward を grad モードで 2 回＋backward を実行し、LoKr+DoRA は両方の forward で結合重みを作り直す。このオプションでは 1 回目を GPU 上の `no_grad` で実行し、再計算と backward をチェックポイントノードの backward 内で行う（`anima_models.NoGradFirstPassCheckpointer`）。1 回目の attention / MLP の LoKr は、アダプタが変わったときだけ作り直す結合重み（勾配累積ではオプティマイザステップごとに 1 回）を読む。キャッシュは `optimizer.step()` のたび・学習ループのステップ末・サンプル画像の後・パラメータのバージョンやストレージが変わったときに作り直され、チェックポイントの中でだけ読まれる。数学は同じ（CPU テスト `tests/test_anima_ckpt_reuse.py`: 出力と全勾配がビット同一）。GPU では丸め程度の差があり得るので `tests/manual_test_anima_ckpt_reuse_gpu.py` で差・時間・VRAM を測ること（未測定）。VRAM: キャッシュ分 約 4.69 GiB（Anima 2.9B、全 Block チェックポイント時、fp16）。キャッシュは学習中ずっと確保されたままで、サンプル画像の生成中も解放されない（無効化は次回その場で作り直す印を付けるだけ）ので、サンプリングに使える VRAM はその分減る。ビット同一でない勾配: チェックポイントの外から全 Block に入るテンソルは、このノードでは Block ごとに先に合計されてから Block 間で合計される（通常のチェックポイントは全使用箇所を平坦に合計）。対象は timestep 埋め込み（`t_embedder`）とテキスト条件 `crossattn_emb`（gradient checkpointing 時にトレーナーがテキスト条件へ `requires_grad_(True)` を付ける。Block ごとの合計はそのテンソルの dtype = fp16 / bf16 で行われる）。4 Block の bf16 トイ模型での実測: テキスト条件勾配 256 要素中 137 要素が異なり、最大差 6.1e-5（最大勾配 6.9e-3）。影響があるのは `llm_adapter`・テキストエンコーダ・`t_embedder` を学習する場合だけで、その勾配はオプション無効時と丸め程度に異なる（llm_adapter・テキストエンコーダ・`t_embedder` のいずれかを学習する場合は起動時に警告を 1 行出して続行。`t_embedder` を学習するのは `TimestepEmbedding` を対象にする LyCORIS preset `anima-full-no-excludes`・`anima-inpaint`。4 Block トイ模型での実測: `t_embedder` の勾配 6 テンソルが最大相対差 9.5e-3（bf16 ストリーム）／4.2e-7（`--anima_stream_fp32`）で異なり、出力と残り 204 テンソルはビット同一）。Block の LoKr / DoRA 勾配はビット同一のまま。`--unsloth_offload_checkpointing`・`--cpu_offload_checkpointing`・`--blocks_to_swap`・`--anima_stock_lycoris` とは併用不可（起動時に拒否。stock の LoKr forward はキャッシュを読まない）。このオプションを適用するのは `anima_train_network.py` だけで、同じパーサを使う `anima_train_addift.py` と `anima_train_leco.py` のデータセット型 iLECO では効果がなく、警告を出す（`--anima_ckpt_reuse_attn` も同じ）。
* `--anima_ckpt_reuse_attn`（フォーク、デフォルト無効。`--anima_ckpt_nograd_merged` と `--attn_mode flash` が必要） - 1 回目の self-attention の出力と `softmax_lse` を保持し、再計算では flash-attn の forward カーネルを再実行せず backward カーネルだけを呼ぶ（`library/attention.py` `_FlashReuse`）。保持したテンソルは Block の backward 後に解放（2048 段 40 Block で約 2.5 GiB）。`--split_attn` とは併用不可。backward カーネル単体（`flash_attn_interface._wrapped_flash_attn_backward`、2.8.4 にはある）を持たない flash-attn では何も保持せず、再計算は従来どおり forward カーネルを実行する（起動時に警告）。
* `--anima_block_compile`（フォーク、デフォルト無効） - DiT の各 Block の `_forward` を、LyCORIS 適用済みの Linear ごと `torch.compile` する（`library/anima_block_compile.py`）。1 マイクロステップあたり Block ごとに ~16 回の Python モジュール呼び出しとそのカーネル起動が ~3 回のコンパイル済みグラフ呼び出しになる。数学は同じ（inductor の融合で ~1 bf16 ulp の丸め差）。多解像度セットのホスト律速な小さい段（Anima 2.9B の 512 / 1024 マイクロステップ: Python とカーネル起動で ~1.1 s、GPU は待ち）が対象で、2048 段は GPU 律速のためほぼ変わらない。CPU ハーネス実測（torch 2.7.1、このフォークの Block と LyCORIS 修正パス、`tests/test_anima_block_compile.py`）: Block ごとに 1 グラフ・グラフ分断なし、出力と勾配は eager と同一（`lokr`+DoRA・`lora`・`tsm`・`tsm-lokr`・`loha`(+DoRA)・`full`・`tlora`・`abba`(+DoRA)・`diag-oft`・`boft`。コンパイル済み backward は呼び出し側の autocast の外でトレースされ、eager の backward と同じ精度になる。全 Block が 1 つのコンパイル済みエントリを共有し、Block 数に関わらず方式ごとに 2 グラフ）、Block あたり forward+backward の起動数 TSM 475 → 153（チェックポイント時 672 → 235）、LoKr+DoRA 736 → 77（980 → 121）。GPU での期待値（未測定）: 512 / 1024 マイクロステップ ~1.1 s → ~0.3〜0.7 s、4 段 batch 1 x 累積 8 のステップで -20〜-35 %。エキスパート選択（TSM stage 1: `n_core` 通り）とチェックポイント方式ごとに最初のステップがコンパイル（Windows で数分、以降は inductor キャッシュ）。サンプル画像・検証・timestep が混在する TSM チャンク（batch > 1 で行ごとに timestep が異なる forward。`--step_rows` の batch 1 は影響なし）は eager で走る。`lokr`(+DoRA)・`lora`・`loha`(+DoRA)・`full`・`tlora`・`abba`(+DoRA)・`diag-oft`・`boft`・`tsm`（stage 1 / 2）・`tsm-lokr` で動作（Anima の `boft` はブロックコンパイルの有無に関わらず `network_dim` >= 6 が必要: BOFT は out_dim / b が 2 の冪になる最大の偶数 b <= dim をブロックサイズにし、adaLN-LoRA の up Linear は 3 x model_channels 幅なのでブロックサイズは 3 x 2^k（6、12、24…）になる）。LoHa と ABBA は行数のコスト規則で分解形と密な再構成を選ぶが、グラフ内ではその選択を Linear ごとにサンプルあたり最大バケットのトークン数（バッチサイズは数えない）で 1 回だけ行う（eager は呼び出しごと）ため、両者が異なる層では同じ数式の丸め違いになる（CUDA の `abba`+DoRA は eager が融合した密 DoRA 形を使うのでほぼ全層）。GoRA・RaLoRA・LoRA² はテスト対象外（グラフ内の DoRA 形は分解形に固定）。`dylora`（forward ごとの乱数ランクがテンソル形状を決め、チェックポイント再計算で再利用される）・`--blocks_to_swap`・RamTorch・`--torch_compile`・`--lycoris_stock` とは併用不可（起動時に拒否）、`--split_attn` は attention ごとに行単位でグラフが分断される（起動時に警告。既定の attn_mode torch・split なしで使う）。サブオプション: `--anima_block_compile_backend`（inductor / aot_eager / eager）、`--anima_block_compile_mode`、`--anima_block_compile_dynamic`（union = 最小〜最大トークン数の 1 バンドで 1 組のグラフ（デフォルト）、bands = 解像度段ごと、static = トークン数ごと）、`--anima_block_compile_band_widen`、`--anima_block_compile_recompile_limit`（デフォルト 128）。採用前の測定手順は英語節の "Measuring"（A B A B の 16 ステップ対、最後の 8 ステップの s/step、`CUDA_MEMLOG=4` でピーク、同じ seed の損失曲線が重なること。CUDA の `--unsloth_offload_checkpointing` では eager のチェックポイント backward が forward の autocast 下で走る（`@custom_bwd`）ため、bf16 程度の差は eager 側の丸め。inductor バックエンドのコンパイル済み backward はその影響を受けず、`aot_eager` / `eager` バックエンドでは eager と同じく autocast 下で走る）。
* `--anima_activation_memory_budget`（フォーク、`--anima_block_compile` かつ `--gradient_checkpointing` なしのとき） - `torch._functorch.config.activation_memory_budget`: backward 用に保存するアクティベーションの割合 (0, 1]。1.0 未満では安い中間値を保存せず backward で再計算し、チェックポイントなしとチェックポイントの間のメモリ調整になる。gradient checkpointing 下では無視（pytorch #166926）。それ自体は速くならず、Block 全体の再計算なしで収まる段を増やすのが狙い。1.0（デフォルト）= 無効。
* `--anima_ckpt_skip_budget_by_tokens`（フォーク、デフォルト無効。`--anima_block_compile`・`--gradient_checkpointing`・チェックポイントを省く Block が必要、torch 2.14 以上） - チェックポイントを省く Block の activation memory budget をトークン段ごとに指定する。昇順のトークン上限と (0, 1] の budget の表で、例 `1024:1.0,9216:0.7` は 1,025〜9,216 トークン（1024・1536 段）で 0.7、512 段と 9,216 超は 1.0（無効）。対象の Block は専用のコンパイル済みエントリを持ち、forward 全体を `torch.autograd.graph.region_activation_memory_budget` の下でトレースする（保存する中間値を減らし、安いものを backward で再計算）。チェックポイントする Block は変わらない。同じ VRAM で省ける Block 数を増やすためのもので、`--anima_ckpt_skip_blocks_by_tokens` の数を一緒に上げないと backward の仕事が増えるだけ。Anima 2.9B LoKr+DoRA の CPU グラフ計測では 0.7 で保存量がほぼ半分（9,216 トークンで 1,112 → 548 MiB）、0.6〜0.9 では matmul と flash forward の再計算なし、0.6 未満は flash forward を再計算しうる（起動時に警告）。GPU での速度は未測定。`--anima_block_compile_backend eager` と `--split_attn` とは併用不可（起動時エラー）。block compile が eager で実行する呼び出し（タイムステップ混在の TSM チャンク、エキスパート混在の routed-lokr チャンク、`--anima_block_compile_recompile_limit` 超過後）には budget が適用されない。
* `--anima_ckpt_skip_keep_free_gib`（フォーク、デフォルト無効。`--gradient_checkpointing` と `--anima_ckpt_skip_blocks_by_tokens`（または N1/N2 のトークン上限）が必要、CUDA のみ） - カード全体でこの GiB 数を空けておく。micro-step ごとに、表のスキップ数を「このプロセスが確保済みの量 + カードの空きのうち余白を超える分」にピークが収まるところまで下げる（上げることはない）。表は上限になるので `1024:all,4096:all,9216:20` のように大きめに書ける。固定の表はカードのある状態に合わせたものなので、デスクトップや他のプログラムが 1 GiB 多く使うと溢れ、Windows ではエラーなしに共有メモリへ広がって micro-step が約 2 倍遅くなる（Anima 2.9B、RTX 5090：16,384 トークンで 3.25 → 7.9 秒）。必要量は実行中に測る：トークン数とスキップ数ごとに、micro-step 開始時からの allocated の増分を記録し、初回は 0, 1, 2, 3 と 1 Block ずつ、隣り合う 2 段の増分が揃ってからは測定済みの点を通る直線で最大 2 倍ずつ増やす。収まらなかった数は、収まらない間は選ばない。カードの空きが余白の 3/4 を下回ったときは `torch.cuda.empty_cache()` を実行し、余白を保てる数でプールを作り直す（効果がない場合は間隔を 16, 32, ... 1,024 micro-step と倍にする）。2026-12-19 の実測（余白 1.5、上の表）：4,029 トークンで 21、9,163 で 8 Block、空きは 1.55 GiB 以上、キャッシュ解放なし、合計時間は固定の表と同等（204.0 秒対 200.5 秒、120 micro-step の短い実行）。制限：トークン数ごとに最初の 6〜7 micro-step は少なめで走る、実行の最初のトークン数では 1 Block 行き過ぎることがある、スキップ数はメモリ状態で決まるので実行ごとに同じにはならない（勾配は同じ）。`--gradient_checkpointing_skip_blocks` だけの固定指定と `--blocks_to_swap` では使えない（`library/ckpt_skip_auto.py`、`tests/test_ckpt_skip_auto.py`）。
* `--anima_tier_timing`（フォーク、デフォルト無効）、`--anima_tier_timing_every`（デフォルト 50） - 各マイクロステップ（1 チャンク = バケットバッチ、または `--anima_micro_batch_max_tokens` / `--step_rows` の切れ端）の forward + backward 時間を、サンプルあたり DiT トークン数の解像度段（512² = 1024・1024² = 4096・1536² = 9216・2048² = 16384 のうち対数尺度で最も近いもの。704x320 の 880 トークンは 512 段）ごとに集計する。CUDA では学習ストリーム上の CUDA イベント対で測り、記録時点で完了済みのものだけを読む（同期なし。`tier_time/pending` が未完了数）。CPU は `perf_counter`。`--anima_tier_timing_every` ステップごとに段別の件数・平均・中央値を tracker へ（`tier_time/<段>/count|mean_ms|median_ms`。tracker なしなら INFO 1 行）、各エポック末に INFO 1 行。無効時はマイクロステップごとに属性チェック 1 回のみ。`--anima_block_compile` の A/B では 512・1024 段の `median_ms` を比較する（2048 段はほぼ変わらないはず。コンパイル実行の最初の報告は初回コンパイル時間を含むので 2 回目以降を読む）。
* `--cuda_memory_fraction`（フォーク、環境変数`CUDA_MEMORY_FRACTION`でも可） - `torch.cuda.set_per_process_memory_fraction`でキャッシングアロケータの予約上限を設定。`--cuda_empty_cache_every_n_steps N` / `--cuda_empty_cache_above_gib G`はオプティマイザステップでNステップごと / 予約量がG GiBを超えたときに`empty_cache`。`CUDA_MEMLOG=N`はNステップごと（およびサンプリング・`save_state`・エポック終了後）にメモリ統計をログ、`CUDA_MEMLOG_FILE=<path>`があればJSON行で書き出す（Nのデフォルト50、`CUDA_MEMLOG=0`で無効）。
* `--anima_crossattn_like_inference`（フォーク、デフォルト無効） - LLMアダプタ出力（クロスアテンションのコンテキスト）を ComfyUI / Forge Neo と同じ長さにする：512トークンまでゼロ埋めし、バッチ内で最長のキャプションより短くはしない。無効時は `--t5_max_token_length` までゼロ埋めされ、そのゼロ行もクロスアテンションの重みを受けるため、学習・サンプルと推論でコンテキストが異なっていた。学習とサンプルの両方に適用、TEキャッシュはそのまま使える。Anima-3.8B の Semantic Connector には適用しない。
* `--anima_sample_like_inference`（フォーク、デフォルト無効、サンプルのみ） - サンプル画像を ComfyUI の euler + simple スケジューラと同じ手順で生成する（simple のシグマ表、latent と更新は fp32、モデル入力は計算 dtype・タイムステップは fp32、denoised 上の CFG、VAE デコード前の逆正規化を fp32、プロンプトは ComfyUI と同じ解析で `\(` `\)` のみエスケープ、強調の重みは適用せず警告）。
* `--cache_text_encoder_outputs` - Qwen3の出力をキャッシュしてメモリ使用量を削減。
* `--cache_latents`, `--cache_latents_to_disk` - Qwen-Image VAEの出力をキャッシュ。
* `--vae_chunk_size` - Qwen-Image VAEのチャンク処理サイズ。メモリ使用量を削減しますが速度が低下します。デフォルトはチャンク処理なし。
* `--vae_disable_cache` - Qwen-Image VAEの内部キャッシュを無効化してメモリ使用量を削減します。

#### 非互換・非サポートの引数

* `--v2`, `--v_parameterization`, `--clip_skip` - Stable Diffusion v1/v2向けの引数。Animaの学習では使用されません。
* `--fp8_base` - Animaではサポートされていません。指定した場合、警告とともに無効化されます。
</details>

### 4.2. Starting Training / 学習の開始

After setting the required arguments, run the command to begin training. The overall flow and how to check logs are the same as in the [train_network.py guide](train_network.md#32-starting-the-training--学習の開始).

<details>
<summary>日本語</summary>

必要な引数を設定したら、コマンドを実行して学習を開始します。全体の流れやログの確認方法は、[train_network.pyのガイド](train_network.md#32-starting-the-training--学習の開始)と同様です。

</details>

## 5. LoRA Target Modules / LoRAの学習対象モジュール

When training LoRA with `anima_train_network.py`, the following modules are targeted by default:

* **DiT Blocks (`Block`)**: Self-attention (`self_attn`), cross-attention (`cross_attn`), and MLP (`mlp`) layers within each transformer block. Modulation (`adaln_modulation`), norm, embedder, and final layers are excluded by default.
* **Embedding layers (`PatchEmbed`, `TimestepEmbedding`) and Final layer (`FinalLayer`)**: Excluded by default but can be included using `include_patterns`.
* **LLM Adapter Blocks (`LLMAdapterTransformerBlock`)**: Only when `--network_args "train_llm_adapter=True"` is specified.
* **Text Encoder (Qwen3)**: Only when `--network_train_unet_only` is NOT specified and `--cache_text_encoder_outputs` is NOT used.

The LoRA network module is `networks.lora_anima`.

### 5.1. Module Selection with Patterns / パターンによるモジュール選択

By default, the following modules are excluded from LoRA via the built-in exclude pattern:
```
.*(_modulation|_norm|_embedder|final_layer).*
```

You can customize which modules are included or excluded using regex patterns in `--network_args`:

* `exclude_patterns` - Exclude modules matching these patterns (in addition to the default exclusion).
* `include_patterns` - Force-include modules matching these patterns, overriding exclusion.

Patterns are matched against the full module name using `re.fullmatch()`.

Example to include the final layer:
```
--network_args "include_patterns=['.*final_layer.*']"
```

Example to additionally exclude MLP layers:
```
--network_args "exclude_patterns=['.*mlp.*']"
```

### 5.2. Regex-based Rank and Learning Rate Control / 正規表現によるランク・学習率の制御

You can specify different ranks (network_dim) and learning rates for modules matching specific regex patterns:

* `network_reg_dims`: Specify ranks for modules matching a regular expression. The format is a comma-separated string of `pattern=rank`.
    * Example: `--network_args "network_reg_dims=.*self_attn.*=8,.*cross_attn.*=4,.*mlp.*=8"`
    * This sets the rank to 8 for self-attention modules, 4 for cross-attention modules, and 8 for MLP modules.
* `network_reg_lrs`: Specify learning rates for modules matching a regular expression. The format is a comma-separated string of `pattern=lr`.
    * Example: `--network_args "network_reg_lrs=.*self_attn.*=1e-4,.*cross_attn.*=5e-5"`
    * This sets the learning rate to `1e-4` for self-attention modules and `5e-5` for cross-attention modules.

**Notes:**

* Settings via `network_reg_dims` and `network_reg_lrs` take precedence over the global `--network_dim` and `--learning_rate` settings.
* Patterns are matched using `re.fullmatch()` against the module's original name (e.g., `blocks.0.self_attn.q_proj`).

### 5.3. LLM Adapter LoRA / LLM Adapter LoRA

To apply LoRA to the LLM Adapter blocks:

```
--network_args "train_llm_adapter=True"
```

In preliminary tests, lowering the learning rate for the LLM Adapter seems to improve stability. Adjust it using something like: `"network_reg_lrs=.*llm_adapter.*=5e-5"`.

### 5.4. Other Network Args / その他のネットワーク引数

* `--network_args "verbose=True"` - Print all LoRA module names and their dimensions.
* `--network_args "rank_dropout=0.1"` - Rank dropout rate.
* `--network_args "module_dropout=0.1"` - Module dropout rate.
* `--network_args "loraplus_lr_ratio=2.0"` - LoRA+ learning rate ratio.
* `--network_args "loraplus_unet_lr_ratio=2.0"` - LoRA+ learning rate ratio for DiT only.
* `--network_args "loraplus_text_encoder_lr_ratio=2.0"` - LoRA+ learning rate ratio for text encoder only.

<details>
<summary>日本語</summary>

`anima_train_network.py`でLoRAを学習させる場合、デフォルトでは以下のモジュールが対象となります。

* **DiTブロック (`Block`)**: 各Transformerブロック内のSelf-attention（`self_attn`）、Cross-attention（`cross_attn`）、MLP（`mlp`）層。モジュレーション（`adaln_modulation`）、norm、embedder、final layerはデフォルトで除外されます。
* **埋め込み層 (`PatchEmbed`, `TimestepEmbedding`) と最終層 (`FinalLayer`)**: デフォルトで除外されますが、`include_patterns`で含めることができます。
* **LLM Adapterブロック (`LLMAdapterTransformerBlock`)**: `--network_args "train_llm_adapter=True"`を指定した場合のみ。
* **テキストエンコーダー (Qwen3)**: `--network_train_unet_only`を指定せず、かつ`--cache_text_encoder_outputs`を使用しない場合のみ。

### 5.1. パターンによるモジュール選択

デフォルトでは以下のモジュールが組み込みの除外パターンによりLoRAから除外されます：
```
.*(_modulation|_norm|_embedder|final_layer).*
```

`--network_args`で正規表現パターンを使用して、含めるモジュールと除外するモジュールをカスタマイズできます：

* `exclude_patterns` - これらのパターンにマッチするモジュールを除外（デフォルトの除外に追加）。
* `include_patterns` - これらのパターンにマッチするモジュールを強制的に含める（除外を上書き）。

パターンは`re.fullmatch()`を使用して完全なモジュール名に対してマッチングされます。

### 5.2. 正規表現によるランク・学習率の制御

正規表現にマッチするモジュールに対して、異なるランクや学習率を指定できます：

* `network_reg_dims`: 正規表現にマッチするモジュールに対してランクを指定します。`pattern=rank`形式の文字列をカンマで区切って指定します。
    * 例: `--network_args "network_reg_dims=.*self_attn.*=8,.*cross_attn.*=4,.*mlp.*=8"`
* `network_reg_lrs`: 正規表現にマッチするモジュールに対して学習率を指定します。`pattern=lr`形式の文字列をカンマで区切って指定します。
    * 例: `--network_args "network_reg_lrs=.*self_attn.*=1e-4,.*cross_attn.*=5e-5"`

**注意点:**
* `network_reg_dims`および`network_reg_lrs`での設定は、全体設定である`--network_dim`や`--learning_rate`よりも優先されます。
* パターンはモジュールのオリジナル名（例: `blocks.0.self_attn.q_proj`）に対して`re.fullmatch()`でマッチングされます。

### 5.3. LLM Adapter LoRA

LLM AdapterブロックにLoRAを適用するには：`--network_args "train_llm_adapter=True"`

簡易な検証ではLLM Adapterの学習率はある程度下げた方が安定するようです。`"network_reg_lrs=.*llm_adapter.*=5e-5"`などで調整してください。

### 5.4. その他のネットワーク引数

* `verbose=True` - 全LoRAモジュール名とdimを表示
* `rank_dropout` - ランクドロップアウト率
* `module_dropout` - モジュールドロップアウト率
* `loraplus_lr_ratio` - LoRA+学習率比率
* `loraplus_unet_lr_ratio` - DiT専用のLoRA+学習率比率
* `loraplus_text_encoder_lr_ratio` - テキストエンコーダー専用のLoRA+学習率比率

</details>

## 6. Using the Trained Model / 学習済みモデルの利用

When training finishes, a LoRA model file (e.g. `my_anima_lora.safetensors`) is saved in the directory specified by `output_dir`. Use this file with inference environments that support Anima, such as ComfyUI with appropriate nodes.

<details>
<summary>日本語</summary>

学習が完了すると、指定した`output_dir`にLoRAモデルファイル（例: `my_anima_lora.safetensors`）が保存されます。このファイルは、Anima モデルに対応した推論環境（例: ComfyUI + 適切なノード）で使用できます。

</details>

## 7. Advanced Settings / 高度な設定

### 7.1. VRAM Usage Optimization / VRAM使用量の最適化

Anima models can be large, so GPUs with limited VRAM may require optimization:

#### Key VRAM Reduction Options

- **`--blocks_to_swap <number>`**: Swaps blocks between CPU and GPU to reduce VRAM usage. Higher numbers save more VRAM but reduce training speed. See model-specific max values in section 4.1.

- **`--unsloth_offload_checkpointing`**: Offloads gradient checkpoints to CPU using async non-blocking transfers. Faster than `--cpu_offload_checkpointing`. Cannot be combined with `--blocks_to_swap`.

- **`--gradient_checkpointing`**: Standard gradient checkpointing to reduce VRAM at the cost of compute.

- **`--cache_text_encoder_outputs`**: Caches Qwen3 outputs so the text encoder can be freed from VRAM during training.

- **`--cache_latents`**: Caches Qwen-Image VAE outputs so the VAE can be freed from VRAM during training.

- **Using Adafactor optimizer**: Can reduce VRAM usage:
  ```
  --optimizer_type adafactor --optimizer_args "relative_step=False" "scale_parameter=False" "warmup_init=False" --lr_scheduler constant_with_warmup --max_grad_norm 0.0
  ```

<details>
<summary>日本語</summary>

Animaモデルは大きい場合があるため、VRAMが限られたGPUでは最適化が必要です。

主要なVRAM削減オプション：
- `--blocks_to_swap`: CPUとGPU間でブロックをスワップ
- `--unsloth_offload_checkpointing`: 非同期転送でアクティベーションをCPUにオフロード
- `--gradient_checkpointing`: 標準的な勾配チェックポイント
- `--cache_text_encoder_outputs`: Qwen3の出力をキャッシュ
- `--cache_latents`: Qwen-Image VAEの出力をキャッシュ
- Adafactorオプティマイザの使用

</details>

### 7.2. Training Settings / 学習設定

#### Timestep Sampling

The `--timestep_sampling` option specifies how timesteps are sampled. The available methods are the same as FLUX training:

- `sigma`: Sigma-based sampling like SD3.
- `uniform`: Uniform random sampling from [0, 1].
- `sigmoid` (default): Sample from Normal(0,1), multiply by `sigmoid_scale`, apply sigmoid. Good general-purpose option.
- `shift`: Like `sigmoid`, but applies the discrete flow shift formula: `t_shifted = (t * shift) / (1 + (shift - 1) * t)`.
- `flux_shift`: Resolution-dependent shift used in FLUX training.

See the [flux_train_network.py guide](flux_train_network.md) for detailed descriptions.

#### Discrete Flow Shift

The `--discrete_flow_shift` option (default `1.0`) only applies when `--timestep_sampling` is set to `shift`. The formula is:

```
t_shifted = (t * shift) / (1 + (shift - 1) * t)
```

#### Loss Weighting

The `--weighting_scheme` option specifies loss weighting by timestep:

- `uniform` (default): Equal weight for all timesteps.
- `sigma_sqrt`: Weight by `sigma^(-2)`.
- `cosmap`: Weight by `2 / (pi * (1 - 2*sigma + 2*sigma^2))`.
- `none`: Same as uniform.
- `logit_normal`, `mode`: Additional schemes from SD3 training. See the [`sd3_train_network.md` guide](sd3_train_network.md) for details.

#### Caption Dropout

Caption dropout uses the `caption_dropout_rate` setting from the dataset configuration (per-subset in TOML). When using `--cache_text_encoder_outputs`, the dropout rate is stored with each cached entry and applied during training, so caption dropout is compatible with text encoder output caching.

**If you change the `caption_dropout_rate` setting, you must delete and regenerate the cache.**

Note: Currently, only Anima supports combining `caption_dropout_rate` with text encoder output caching.

<details>
<summary>日本語</summary>

#### タイムステップサンプリング

`--timestep_sampling`でタイムステップのサンプリング方法を指定します。FLUX学習と同じ方法が利用できます：

- `sigma`: SD3と同様のシグマベースサンプリング。
- `uniform`: [0, 1]の一様分布からサンプリング。
- `sigmoid`（デフォルト）: 正規分布からサンプリングし、sigmoidを適用。汎用的なオプション。
- `shift`: `sigmoid`と同様だが、離散フローシフトの式を適用。
- `flux_shift`: FLUX学習で使用される解像度依存のシフト。

詳細は[flux_train_network.pyのガイド](flux_train_network.md)を参照してください。

#### 離散フローシフト

`--discrete_flow_shift`（デフォルト`1.0`）は`--timestep_sampling`が`shift`の場合のみ適用されます。

#### 損失の重み付け

`--weighting_scheme`でタイムステップごとの損失の重み付けを指定します。

#### キャプションドロップアウト

キャプションドロップアウトにはデータセット設定（TOMLでのサブセット単位）の`caption_dropout_rate`を使用します。`--cache_text_encoder_outputs`使用時は、ドロップアウト率が各キャッシュエントリとともに保存され、学習中に適用されるため、テキストエンコーダー出力キャッシュと同時に使用できます。

**`caption_dropout_rate`の設定を変えた場合、キャッシュを削除し、再生成する必要があります。**

※`caption_dropout_rate`をテキストエンコーダー出力キャッシュと組み合わせられるのは、今のところAnimaのみです。

</details>

### 7.3. Text Encoder LoRA Support / Text Encoder LoRAのサポート

Anima LoRA training supports training Qwen3 text encoder LoRA:

- To train only DiT: specify `--network_train_unet_only`
- To train DiT and Qwen3: omit `--network_train_unet_only` and do NOT use `--cache_text_encoder_outputs`

You can specify a separate learning rate for Qwen3 with `--text_encoder_lr`. If not specified, the default `--learning_rate` is used.

Note: When `--cache_text_encoder_outputs` is used, text encoder outputs are pre-computed and the text encoder is removed from GPU, so text encoder LoRA cannot be trained.

<details>
<summary>日本語</summary>

Anima LoRA学習では、Qwen3テキストエンコーダーのLoRAもトレーニングできます。

- DiTのみ学習: `--network_train_unet_only`を指定
- DiTとQwen3を学習: `--network_train_unet_only`を省略し、`--cache_text_encoder_outputs`を使用しない

Qwen3に個別の学習率を指定するには`--text_encoder_lr`を使用します。未指定の場合は`--learning_rate`が使われます。

注意: `--cache_text_encoder_outputs`を使用する場合、テキストエンコーダーの出力が事前に計算されGPUから解放されるため、テキストエンコーダーLoRAは学習できません。

</details>

## 8. Other Training Options / その他の学習オプション

- **`--loss_type`**: Loss function for training. Default `l2`.
  - `l1`: L1 loss.
  - `l2`: L2 loss (mean squared error).
  - `huber`: Huber loss.
  - `smooth_l1`: Smooth L1 loss.

- **`--huber_schedule`**, **`--huber_c`**, **`--huber_scale`**: Parameters for Huber loss when `--loss_type` is `huber` or `smooth_l1`.

- **`--ip_noise_gamma`**, **`--ip_noise_gamma_random_strength`**: Input Perturbation noise gamma values.

- **`--fused_backward_pass`**: Fuses the backward pass and optimizer step to reduce VRAM usage. Only works with Adafactor. For details, see the [`sdxl_train_network.py` guide](sdxl_train_network.md).

- **`--weighting_scheme`**, **`--logit_mean`**, **`--logit_std`**, **`--mode_scale`**: Timestep loss weighting options. For details, refer to the [`sd3_train_network.md` guide](sd3_train_network.md).

<details>
<summary>日本語</summary>

- **`--loss_type`**: 学習に用いる損失関数。デフォルト`l2`。`l1`, `l2`, `huber`, `smooth_l1`から選択。
- **`--huber_schedule`**, **`--huber_c`**, **`--huber_scale`**: Huber損失のパラメータ。
- **`--ip_noise_gamma`**: Input Perturbationノイズガンマ値。
- **`--fused_backward_pass`**: バックワードパスとオプティマイザステップの融合。
- **`--weighting_scheme`** 等: タイムステップ損失の重み付け。詳細は[`sd3_train_network.md`](sd3_train_network.md)を参照。

</details>

## 9. Related Tools / 関連ツール

### `networks/anima_convert_lora_to_comfy.py`

A script to convert LoRA models to ComfyUI-compatible format. ComfyUI does not directly support sd-scripts format Qwen3 LoRA, so conversion is necessary (conversion may not be needed for DiT-only LoRA). You can convert from the sd-scripts format to ComfyUI format with:

```bash
python networks/convert_anima_lora_to_comfy.py path/to/source.safetensors path/to/destination.safetensors
```

Using the `--reverse` option allows conversion in the opposite direction (ComfyUI format to sd-scripts format). However, reverse conversion is only possible for LoRAs converted by this script. LoRAs created with other training tools cannot be converted.

<details>
<summary>日本語</summary>

**`networks/convert_anima_lora_to_comfy.py`**

LoRAモデルをComfyUI互換形式に変換するスクリプト。ComfyUIがsd-scripts形式のQwen3 LoRAを直接サポートしていないため、変換が必要です（DiTのみのLoRAの場合は変換不要のようです）。sd-scripts形式からComfyUI形式への変換は以下のコマンドで行います：

```bash
python networks/convert_anima_lora_to_comfy.py path/to/source.safetensors path/to/destination.safetensors
```

`--reverse`オプションを付けると、逆変換（ComfyUI形式からsd-scripts形式）も可能です。ただし、逆変換ができるのはこのスクリプトで変換したLoRAに限ります。他の学習ツールで作成したLoRAは変換できません。

</details>


## 9.5 High-Frequency Token Latent Loss

`--hf_scale`, `--hf_exponent`, `--hf_patch` enable the High-Frequency Token latent loss
(an opt-in auxiliary term weighting per-token x0-MSE by clean-token detail). Use
`--hf_patch 2` for Anima latent space. The term is skipped on the `--ileco` / `--addift`
teacher-distillation paths (no analytic clean x0). See the
[advanced guide](train_network_advanced.md#210-high-frequency-token-latent-loss) for the
full specification.

## 10. Others / その他

### Metadata Saved in LoRA Models

The following metadata is saved in the LoRA model file:

* `ss_weighting_scheme`
* `ss_logit_mean`
* `ss_logit_std`
* `ss_mode_scale`
* `ss_timestep_sampling`
* `ss_sigmoid_scale`
* `ss_discrete_flow_shift`

<details>
<summary>日本語</summary>

`anima_train_network.py`には、サンプル画像の生成 (`--sample_prompts`など) や詳細なオプティマイザ設定など、`train_network.py`と共通の機能も多く存在します。これらについては、[`train_network.py`のガイド](train_network.md#5-other-features--その他の機能)やスクリプトのヘルプ (`python anima_train_network.py --help`) を参照してください。

### LoRAモデルに保存されるメタデータ

以下のメタデータがLoRAモデルファイルに保存されます：

* `ss_weighting_scheme`
* `ss_logit_mean`
* `ss_logit_std`
* `ss_mode_scale`
* `ss_timestep_sampling`
* `ss_sigmoid_scale`
* `ss_discrete_flow_shift`

</details>
