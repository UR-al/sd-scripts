# kohya upstream 수동 이식 보고서 (2026-11-26)

작업 기준: `feat/upstream-port-1126`, `9b25b16c`. 지정 worktree 안에서만 수동 이식했으며 merge/cherry-pick/push를 사용하지 않았다.
모든 Python 프로세스는 지정 `venv_t214`에서 `CUDA_VISIBLE_DEVICES=-1`, worktree의 `.upport-test-tmp`를 TEMP/TMP로 사용한다.
실제 모델 로딩은 허용된 Qwen-Image VAE의 CPU 검증만 수행한다. 학습 및 실제 DiT/TE 로딩은 수행하지 않는다.

## 1. Qwen-Image 2D VAE 및 공간 청크

- 검토한 원본: `575da531`, `e408711f`, `cdf0187b`, `07a1bd49`, `4dbbd3b3`; 포크 차이 `797325cd`.
- 새로운 2D VAE와 공식/ComfyUI 가중치 변환을 이식했다. temporal conv는 제외하고 causal kernel의 마지막 시간 슬라이스를 사용한다.
- Anima network/full/ControlNet 학습 및 minimal inference 로더를 공통 dispatcher에 연결했다. `--qwen_image_vae_2d` 기본값은 false이며 기존 호출자도 3D 경로를 유지한다.
- 포크 전용 `decode_to_pixels(..., fp32_unnormalize=True)`를 2D에도 구현하여 `--anima_sample_like_inference`를 보존했다.
- upstream 최종 청크 diff의 출력 크기 공식만 적용하면 `chunk_size=2`, stride=2의 짧은 마지막 입력에서 여전히 kernel 오류가 재현된다. 초기 수정의 출력 행 기준 receptive field 계산을 사용하되 결과 crop/zero-fill 보정은 제거했다. 입력 청크 메모리 예산을 유지하고 실제 convolution 결과만 연결한다. 비활성 기본 경로는 원래 convolution과 같다.
- TDD: 청크 크기/홀짝/stride 경계 36개 중 기존 코드에서 6개 실패, 최종 upstream 두 줄만 적용한 뒤 2개 실패를 확인하고 모두 통과시켰다. 2D 모듈 미구현 상태의 테스트 수집 실패도 확인했다.
- 실제 가중치: `config_anima29.toml`의 `C:/sd-webui-forge-classic/models/VAE/qwen_image_vae.safetensors`. fp32 CPU, 256×384 및 세로형 512×128(chunk=16)을 동일 입력으로 비교했다. latent 최대 절대차 ≤1.79e-6, 동일 latent의 decode 최대 절대차 ≤1.98e-4. 허용오차 latent atol/rtol=2e-4, decode=3e-4. 파일 미존재 시 해당 테스트만 skip한다.
- bf16 소형 VAE에서 fp32 역정규화 on/off, 4D/5D 입력의 디코드가 정확히 일치했다. 영상 입력 거절 및 옵션 기본값도 검사했다.
- GPU 속도/VRAM 및 실제 GPU dtype별 수치는 미측정이며 별도 GPU 검증이 필요하다. upstream의 속도/VRAM 개선 수치를 이 포크의 실측값으로 주장하지 않는다.
- 1그룹 검증: 신규 VAE 테스트 46개 + 기존 `test_anima_crossattn_like_inference.py` 23개 = **69 passed**, 41.37초.

## 2. train_util 작은 수정

- 원본: `409ce9d6`, `d740b5ba`, `c3e2f3e3`, `8dbdefba`.
- upstream의 분리된 dataset 파일 구조를 가져오지 않고 포크의 `library/train_util.py`에 반영했다.
- 무작위 캡션 처리와 TE 캐시용 canonical 처리 모두 `caption_separator + 공백`으로 토큰을 합친다. Anima 3.8B/MOSS의 별도 canonical 함수도 같은 한 줄을 반영하여 캐시/실시간 처리의 일치를 유지한다. 쉼표 기본값의 결과는 유지된다.
- FineTuning 캐시 탐색은 해석된 이미지 경로와 normpath로 비교하고, 발견한 파일을 `image_info.latents_npz`에 지정한다. 상대/절대 metadata 경로와 이름 접두사가 겹치는 두 파일을 실제 소형 NPZ로 검증했다.
- JSONL width/height를 image_size로 전달하고, FineTuning 쪽에도 미설정 캐시 strategy 가드를 넣었다. 트리아지에서 이미 있다고 본 가드는 DreamBooth 쪽에만 있어 FineTuning에서는 필요했다.
- dataset debug는 conditioning 값이 None이면 masked_images로 넘어가며 둘 다 None이면 건너뛴다. GUI 경계만 대체하여 표시되는 픽셀과 우선순위를 검사했다.
- TDD: 신규 12개 중 수정 전 9개 실패/3개 통과. 경로 문자열의 slash 표현 대신 같은 파일인지 비교하도록 신규 테스트를 바로잡았다. 최종 신규/관련 기존 테스트 **48 passed**, 9.20초. 기존 테스트 변경 없음.
- 전체 회귀 첫 실행에서 Anima 3.8B/MOSS canonical의 구분자 불일치 2건을 추가 발견하고 위 두 join을 수정했다. 기존 OFT 2건 외의 이 회귀 실패는 해결 후 전체 (a)를 재실행했다.

## 3. Anima --show_timesteps

- 원본: `0c9a0528`, `8b1bfe3c`. 기존 MOSS용 공통 renderer를 사용하고 반올림 함수 및 upstream의 두 회귀 테스트를 이식했다.
- Anima network CLI에서 runtime 패치/모델 준비 전에 preview로 분기한다. 옵션이 없으면 기존 학습 분기 그대로다.
- upstream의 단순 sampler 조합 대신 포크의 `timestep_presets.resolve/set_epoch`, `AdaptiveTimestepManager.sample_timesteps`, `flux_train_utils.get_noisy_model_input_and_timesteps(..., fixed_timesteps=..., is_train=True)`를 사용한다. 입력 해상도, mixed_precision/stream_fp32 timestep dtype, min-SNR loss weighting을 반영한다.
- `--show_timesteps_epoch`로 scale_resume 이후 style 분포를 볼 수 있다. adaptive는 초기 상태 또는 `--resume` 아래 `adaptive_sampler_state.json`만 복구한다. zero latent에 조건부인 분포이며 미래의 학습된 분포/실제 데이터 전체 분포는 아니라는 점을 출력한다. DiT/TE/VAE와 학습 optimizer checkpoint를 로드하지 않는다.
- iLECO/ADDifT 별도 경로와 TSM grouped routing은 모델 없는 preview에서 명시적으로 거절한다. 실제와 다른 일반 sampler 결과를 표시하지 않는다.
- 기본 preview 100000개, `--show_timesteps_samples`로 수 조정 가능. CPU에서 console/image를 지원한다. 기존 학습의 샘플링 코드는 수정하지 않았다.
- TDD: rounding 함수 미구현으로 수집 실패 확인, preview 구현 전 신규 15개 실패 확인. 최종 신규 23개 + 기존 preset 14개 = **37 passed**, 18.91초. 동일 seed로 실제 noising 함수 및 복구된 adaptive sampler와 정확 일치, CLI 조기 종료를 검증했다.

## 4. LoRA 도구

- QR 원본 `ed77c56d`, `11c05917`과 문서 정정 `c6b82d2f`를 검토했다. 요청 목록의 `4826d647`는 실제로 **MOSS TE streaming PR #2478 merge**이며 resize_lora 변경이 없다. 범위 밖의 MOSS 변경은 이식하지 않았다.
- 기존 `extract_linear/conv`, `merge_linear/conv`, 기본 merged 경로를 그대로 두고 opt-in QR 분기만 추가했다. `svd_lowrank_niter=2` 기본값, 포크의 DoRA fp32 dtype 보존 reader/writer도 유지했다. QR rank 증가 시 zero up 열과 orthonormal nonzero down 행을 추가한다.
- 베이스 `9b25b16c`의 resize 모듈을 임시 파일에 읽어 같은 입력의 linear/conv × 3 ranks × 4 dynamic modes **24건**을 비교했다. 기본 경로의 모든 저장 tensor가 **bit-identical**했다. 2048 초과 대형 행렬은 실행하지 않았으나 해당 기존 low-rank 분기 코드는 변경하지 않았다.
- EMA 원본 `d97b6739`, 문서 정정 `d6f9aab7`. fixed beta, beta→beta2 보간, Power Function EMA, mtime/명시 순서, dtype 복원, 마지막 metadata와 hash 갱신을 지원한다. 포크에 없는 model_io 대신 기존 train_util hash 함수를 사용한다.
- EMA는 **같은 학습 trajectory의 plain LoRA 파라미터 평균**이다. plain LoRA조차 factor 평균의 곱은 delta 행렬 평균이 아니므로 둘을 같은 것으로 주장하지 않는다. 독립 학습/재분해된 LoRA 혼합용이 아니다.
- **LoKr/DoRA 거절**: lokr_w1/lokr_w2 및 분해 변형, dora_scale(fp32 포함), magnitude-vector 키를 거절한다. LoKr factor 평균은 Kronecker product 평균과 다르고 DoRA는 base weight 정규화가 필요하다. 알 수 없는 형식, 불완전 pair, 다른 키/shape/alpha, 비유한 weight도 거절한다.
- 모든 입력 검증 후 임시 safetensors를 atomic replace로 게시한다. 입력 파일 덮어쓰기와 중복 입력을 거절한다. 원본 목록을 제자리 sort하지 않는다.
- upstream Power Function EMA는 두 번째 checkpoint에서 t=1/beta=0을 사용해 첫 checkpoint를 버린다. 첫 checkpoint를 t=1로 세어 이후 t=2부터 갱신하도록 고쳤다. gamma=0인 경우 세 checkpoint의 산술평균이 되는 독립 테스트로 검증했다.
- TDD: QR 신규 12개가 구현 전 실패, EMA는 모듈 없음으로 수집 실패를 확인했다. 합성 safetensors 신규 45개 + 기존 DoRA 도구 13개 = **58 passed**, 9.18초.
- 사용법과 한계: `docs/lora_post_hoc_ema.md`. QR GPU 성능은 측정하지 않았다. EMA는 CPU 전용이다.

## 최종 검증 환경과 재현 명령

아래 명령은 worktree에서 PowerShell로 실행한다. 임시 runner와 로그는 `.upport-test-tmp` 안에 있으며 커밋하지 않는다.
기존 테스트는 하나도 수정하지 않았다. 아래 세 호출은 별도 Python 프로세스이며, 신규 전체 검증 종료 후 회귀 (a)/(b)를 시작했다.

```powershell
$py = '<LoRA_Easy_Training_Scripts>\backend\sd_scripts\venv_t214\Scripts\python.exe'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:TEMP = Join-Path (Get-Location) '.upport-test-tmp'
$env:TMP = $env:TEMP
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
$env:TORCHINDUCTOR_CACHE_DIR = Join-Path $env:TEMP 'torchinductor'
$env:TRITON_CACHE_DIR = Join-Path $env:TEMP 'triton'

# 신규 테스트 전체
& $py -m pytest tests/test_qwen_image_autoencoder_kl_2d.py tests/test_qwen_vae_chunking.py tests/test_qwen_vae_cpu_equivalence.py tests/test_train_util_upstream_fixes.py tests/library/test_timestep_visualization.py tests/test_anima_show_timesteps.py tests/test_resize_lora_qr.py tests/test_lora_post_hoc_ema.py -q --tb=short

# 회귀 (a)
& $py -m pytest tests/test_lycoris_algo_fixes.py tests/test_tsm_lokr.py tests/test_dora_lr.py tests/test_lycoris_dora_tools.py tests/test_lycoris_stock_flag.py tests/test_caption_lines_and_alpha.py tests/test_caption_processing_order.py tests/test_caption_variant_lines_stratified.py tests/test_anima_te_caption_cache.py tests/test_cache_source_signature.py tests/test_subset_batch_size.py tests/test_subset_resolution.py tests/test_micro_batch.py tests/test_empty_dataset_exit.py tests/test_anima_ckpt_skip_blocks.py -q --tb=short

# 회귀 (b)
& $py -m pytest tests/test_anima_block_compile.py tests/test_anima_ckpt_reuse.py -q --tb=short
```

신규 전체(캡션 보완 후 재실행): **126 passed**, skip/failure 없음, 63.19초. 실제 VAE 2개 CPU 비교도 skip 없이 포함했다.
로그: `.upport-test-tmp/new-tests-final.log`, `.upport-test-tmp/regression-a.log`, `.upport-test-tmp/regression-b.log`.

기존 OFT 실패는 `9b25b16c`를 worktree 내부 임시 디렉터리에 `git archive`로 풀어 같은 Python/env로 재현했다(**2 failed**, 8.77초).

- `tests/test_lycoris_algo_fixes.py::test_oft_output_rotation_matches_rebuilt_weight[case3-8]`
- `tests/test_lycoris_algo_fixes.py::test_oft_output_rotation_matches_rebuilt_weight[case3-256]`

두 건 모두 설치된 `lycoris/modules/diag_oft.py:259`의 `oft_out.view(*shape, -1)`에서 non-contiguous stride 오류가 난다.
관련 LyCORIS 구현과 기존 테스트는 변경하지 않았다. 베이스 증거 로그: `.upport-test-tmp/base-oft.log`.

회귀 (a) 최종: **1001 passed, 2 failed**, skip 없음, 284.91초. 위 베이스 재현 OFT 두 건만 실패했다.
첫 실행은 999 passed/4 failed였고, 추가 두 캡션 실패를 고친 뒤 요청한 15개 파일 전체를 별도 프로세스로 다시 검증했다.

회귀 (b): **106 passed, 41 skipped**, failure 없음, 759.23초. skip은 기존 테스트의 CPU bf16 backward/flash-attn 지원 조건에 따른 것이다.
이 세트는 (a)와 다른 프로세스에서 실행하여 전역 패치 상태를 분리했다. 실제 GPU 커널/VRAM/속도 검증은 포함하지 않는다.

최종 변경 범위는 요청한 네 그룹과 그 테스트/문서다. 그룹당 한 커밋으로 정리했고, push하지 않았다.
테스트 산출물/베이스 비교용 소스는 `.upport-test-tmp`에만 남겨 커밋에서 제외했다. `git diff --check`를 통과했다.

## 검토 반영 (11-26)

Claude 검토의 확인된 5개 항목을 테스트부터 재현하고 수정했다. 기존 네 이식 커밋 뒤에 추가 커밋 하나로 반영한다.

1. **FineTuning 캐시 파일명 일치**: 같은 디렉터리에서 basename 전체가 `<이미지 stem>_<W>x<H><cache_suffix>`와 일치할 때만 후보로 선택한다. stem과 suffix는 정규식 escape 처리했다. `img10`이 메타데이터에 없는 경우와 `image_size`를 가진 경우 모두 `img1`이 `img10` 캐시의 크기를 읽는 실패를 확인한 뒤 수정했다.
2. **캐시 발견과 유효성 검사 분리**: 발견한 npz는 크기를 알아내는 데만 사용한다. `absolute_path`는 이미지 경로로 유지하고 생성 시 `latents_npz`를 설정하지 않는다. 변경된 이미지 때문에 캐시의 크기를 신뢰할 수 없으면 실제 이미지에서 크기를 다시 읽는다. 정상 캐시 패스에서 bucket, flip, alpha mask, augmentation variants/hash, 원본 변경 여부를 검사하고 필요하면 재생성한다. jitter의 이전 패스에서 설정된 disk 경로도 다음 해상도의 검사를 건너뛰지 않도록 했다.
   - 원본이 없는 유효 캐시는 **정상 검사에 통과한 경우에만 재사용**한다. 절대/상대 메타데이터 경로 모두 실제 캐시 패스를 거쳐 재사용하며 인코더를 호출하지 않는 것을 확인했다. 원본이 없고 필요한 flip 캐시도 없는 경우에는 재생성할 원본을 읽다가 `FileNotFoundError`로 중단한다. 유효하지 않은 캐시를 조용히 사용하는 예외는 두지 않았다. 기존의 명시적 `skip_cache_check` 옵션 동작은 유지한다.
3. **ImageInfo 키워드 인자**: 위치 인자로 잘못 전달되던 `is_val`, `absolute_path`, `caption_dropout_rate`를 명시적인 키워드 인자로 전달한다. 실제 이미지 경로, `is_reg=False`, `is_val=False`, dropout 0.25를 검증한다.
4. **CPU adaptive 미리보기 fp32**: 미리보기의 adaptive manager, 가상 latent, noising 입력 dtype을 float32로 고정했다. fp16/bf16의 CPU Dirichlet/Beta 미지원 오류를 각각 재현했으며 수정 후 정상 샘플링을 확인했다. 실제 학습의 mixed precision 설정과 샘플러 경로는 변경하지 않았다.
5. **히스토그램 정밀도**: binning 입력을 float32로 변환하고 기존 `np.rint` 반올림은 유지한다. 이미 half로 양자화된 값은 이후 cast만으로 복구되지 않으므로 위 미리보기 샘플링 자체도 fp32로 수행한다. fp16 균등 샘플에서 512~997 구간의 짝수/홀수 개수가 23,910/8,030으로 갈리는 실패를 확인했다. fp16/bf16 설정 모두 고정 seed 65,536개 샘플의 짝수/홀수 비율이 0.9~1.1인지 검사한다. 문서와 미리보기 헤더에도 CPU fp32 동작을 명시했다.

검증은 동일 Python과 `.upport-test-tmp/run-python.ps1` 환경으로 수행했다. 모든 Python 프로세스의 `CUDA_VISIBLE_DEVICES=-1`, TEMP/TMP 및 컴파일 캐시는 worktree 내부로 제한했다. DiT/TE 로딩·학습·GPU 실행·push는 하지 않았다.

- 실패 재현: 파일명 충돌 **2 failed**, ImageInfo **1 failed**, 캐시 발견/검증 **11 failed**, 미리보기 신규 검사 **6 failed, 2 passed**. 로그는 `.upport-test-tmp/review-*-red.log`에 있다.
- 수정 후 집중 검사: 캐시/메타데이터/기존 캡션·debug **24 passed**, 미리보기/반올림 **29 passed**.
- 신규 테스트 8개 파일 전체: **144 passed**, failure/skip 없음, **57.29초**. 기존 126개에서 18개 증가했고 실제 VAE CPU 동등성 검사도 통과했다. 기존 캐시 테스트는 생성 직후 경로 확인에서 정상 검사 후 재사용·값 확인으로 강화했고, 기존 dtype 테스트는 검토에서 요청한 CPU fp32 계약으로 바꿔 fp16/bf16 및 stream 옵션 조합을 검사한다. 로그: `.upport-test-tmp/review-new-tests.log`.
- 회귀 (a), 지정 15개 파일 전체: **1001 passed, 2 failed**, skip 없음, **201.40초**. 위에 기록한 기존 OFT `case3-8`, `case3-256`의 `diag_oft.py:259` non-contiguous `view` 오류 두 건과 일치하며 새로운 실패는 없다. 로그: `.upport-test-tmp/review-regression-a.log`.
- 회귀 (b), 지정 2개 파일 전체: **106 passed, 41 skipped**, failure 없음, **595.71초**. skip 41개는 모두 `tests/test_anima_block_compile.py:342`의 `no bf16 backward on this CPU` 조건이다. 로그: `.upport-test-tmp/review-regression-b.log`.

신규 테스트가 끝난 뒤 회귀 (a), (b)를 각각 별도 Python 프로세스로 실행했다. 수정 후 신규/회귀 테스트의 새로운 실패는 없으며, 기존 OFT 두 실패를 그대로 보고한다. 최종 `git diff --check`를 통과했다. 테스트 파일과 보고서를 포함한 변경은 추가 로컬 커밋 하나로 정리하고 push하지 않는다.

원래 VAE·LoRA 도구 구현은 수정하지 않았다. 기존 보고서의 VAE 속도/VRAM 및 실제 GPU 커널 검증 보류는 그대로이며, 이번 다섯 수정의 기능 검증은 CPU에서 완료했다.
