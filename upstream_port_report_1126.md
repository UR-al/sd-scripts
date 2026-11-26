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
- 무작위 캡션 처리와 TE 캐시용 canonical 처리 두 곳 모두 `caption_separator + 공백`으로 토큰을 합친다. 쉼표 기본값의 결과는 유지된다.
- FineTuning 캐시 탐색은 해석된 이미지 경로와 normpath로 비교하고, 발견한 파일을 `image_info.latents_npz`에 지정한다. 상대/절대 metadata 경로와 이름 접두사가 겹치는 두 파일을 실제 소형 NPZ로 검증했다.
- JSONL width/height를 image_size로 전달하고, FineTuning 쪽에도 미설정 캐시 strategy 가드를 넣었다. 트리아지에서 이미 있다고 본 가드는 DreamBooth 쪽에만 있어 FineTuning에서는 필요했다.
- dataset debug는 conditioning 값이 None이면 masked_images로 넘어가며 둘 다 None이면 건너뛴다. GUI 경계만 대체하여 표시되는 픽셀과 우선순위를 검사했다.
- TDD: 신규 12개 중 수정 전 9개 실패/3개 통과. 경로 문자열의 slash 표현 대신 같은 파일인지 비교하도록 신규 테스트를 바로잡았다. 최종 신규/관련 기존 테스트 **48 passed**, 9.20초. 기존 테스트 변경 없음.

## 3. Anima --show_timesteps

- 원본: `0c9a0528`, `8b1bfe3c`. 기존 MOSS용 공통 renderer를 사용하고 반올림 함수 및 upstream의 두 회귀 테스트를 이식했다.
- Anima CLI에서 runtime 패치/모델 준비 전에 preview로 분기한다. 옵션이 없으면 기존 학습 분기 그대로다.
- upstream의 단순 sampler 조합 대신 포크의 `timestep_presets.resolve/set_epoch`, `AdaptiveTimestepManager.sample_timesteps`, `flux_train_utils.get_noisy_model_input_and_timesteps(..., fixed_timesteps=..., is_train=True)`를 사용한다. 입력 해상도, mixed_precision/stream_fp32 timestep dtype, min-SNR loss weighting을 반영한다.
- `--show_timesteps_epoch`로 scale_resume 이후 style 분포를 볼 수 있다. adaptive는 초기 상태 또는 `--resume` 아래 `adaptive_sampler_state.json`만 복구한다. zero latent에 조건부인 분포이며 미래의 학습된 분포/실제 데이터 전체 분포는 아니라는 점을 출력한다. DiT/TE/VAE와 학습 optimizer checkpoint를 로드하지 않는다.
- iLECO/ADDifT 별도 경로와 TSM grouped routing은 모델 없는 preview에서 명시적으로 거절한다. 실제와 다른 일반 sampler 결과를 표시하지 않는다.
- 기본 preview 100000개, `--show_timesteps_samples`로 수 조정 가능. CPU에서 console/image를 지원한다. 기존 학습의 샘플링 코드는 수정하지 않았다.
- TDD: rounding 함수 미구현으로 수집 실패 확인, preview 구현 전 신규 15개 실패 확인. 최종 신규 23개 + 기존 preset 14개 = **37 passed**, 18.91초. 동일 seed로 실제 noising 함수 및 복구된 adaptive sampler와 정확 일치, CLI 조기 종료를 검증했다.
