# Anima 부분 그래디언트 체크포인팅 구현 보고서 (2026-11-26)

작업 위치: `sd_scripts_gcskip`, 브랜치 `feat/gc-skip-blocks`, 기준 `652446e1`.
설계 본문 §2.1·2.2·2.4·4.1과 요청한 probe를 구현했다. 실제 모델 가중치 로드, GPU 사용, 실학습, push는 하지 않았다.

## 변경 파일

- `library/anima_models.py`: upstream `7a4153da`와 같은 메서드 시그니처, 끝쪽 k개 제외, 범위 검사, 재활성화, `_ckpt_skip_blocks`, debug 로그.
- `anima_train_network.py`: 고정 N과 토큰 상한 표, `all`, N1/N2 줄임말, 시작 시 검증, 모델 로드 후 상한 검사, k 캐시, prepare의 offload 재적용, k별 최초 debug 로그, opt-in probe.
- `tests/test_anima_ckpt_skip_blocks.py`: 11개 CPU 사례. 모델 플래그·파서/선택·검증·전환·prepare·probe, fp32/V3 bf16 LoKr 기울기, 저장 텐서 피크 순서, plain/V3 컴파일 그래프 수를 검증한다.
- `tests/test_anima_speedups.py`, `tests/test_anima_ckpt_reuse_review.py`: 반환값을 정수 k로, 기존 HALF의 짝수/홀수 기대를 **끝쪽 절반 유지**로 변경했다. 기존 기울기·출력 비교의 허용오차는 완화하지 않았다.
- 이 보고서.

## 설계 적용과 차이

- 기능 범위 이탈 없음. 다른 워크트리로의 cherry-pick, 설정 변경, MOSS 변경, GPU 측정은 하지 않았다.
- `validate_checkpoint_token_limits`와 `CKPT_HALF` 이름은 호환용으로 남겼다. 실제 처리는 새 검증 함수와 `partial` 의미를 사용한다.
- 숫자와 `all` 사이의 순서는 실제 블록 수가 필요하므로 prepare에서 최종 검증한다. 예를 들어 4블록에서 `1024:4,4096:all`은 허용하고 `1024:3,4096:all`은 거부한다.
- 모델 API·파서·선택/검증·전환·prepare·probe는 실패 확인 후 구현했다. 기울기·메모리·컴파일 특성 테스트는 구현된 API에 추가한 검증으로 최초 실행부터 통과했다. 따라서 이 세 그룹에는 요청한 개별 Red→Green 순서를 지키지 못했다.
- 메모리 순서는 6블록 장난감 계산의 reentrant checkpoint와 `saved_tensors_hooks`/weakref finalize로 검증했다. 실제 GPU 할당량을 측정한 결과는 아니다.

## CPU 검증

모든 Python 실행은 지정된 `backend/sd_scripts/venv_t214/Scripts/python.exe`를 이 워크트리에서 사용했다. `CUDA_VISIBLE_DEVICES=-1`, `TEMP`/`TMP=.gcskip-test-tmp/temp`, `PYTHONDONTWRITEBYTECODE=1`을 설정했다. 컴파일 캐시도 `.gcskip-test-tmp` 아래로 지정했다. 테스트 실행은 `-B -m pytest -q -p no:cacheprovider`이며, 일반 회귀와 compile/reuse 회귀는 각각 새 프로세스에서 실행했다.

| 검증 대상 | passed | failed | skipped |
|---|---:|---:|---:|
| `test_anima_ckpt_skip_blocks.py` | 11 | 0 | 0 |
| `test_anima_speedups.py` | 11 | 0 | 0 |
| `test_anima_ckpt_reuse_review.py` | 30 | 0 | 0 |
| 요청한 일반 회귀 14개 파일 | 984 | 2 | 0 |
| `test_anima_block_compile.py` | 67 | 0 | 41 |
| `test_anima_ckpt_reuse.py` | 39 | 0 | 0 |
| 합계 (재실행/기준 커밋 대조 제외) | 1142 | 2 | 41 |

첫 세 파일의 통합 실행은 52 passed. 신규 파일은 bf16 허용오차를 `atol=1e-7, rtol=2^-6`으로 강화한 뒤 다시 실행해 11 passed를 확인했다(fp32는 `atol=1e-5, rtol=0`). plain/V3에서 초기 체제 생성 후 k를 10번 전환해도 재컴파일이 늘지 않았다.

마지막 두 파일의 새 프로세스 실행은 106 passed / 0 failed / 41 skipped. 스킵 41건의 기존 사유는 모두 `no bf16 backward on this CPU`이다. 신규 V3 테스트는 기존 review fixture처럼 oneDNN을 끈 CPU bf16 autocast로 실제 backward를 검증했다. 기존 스킵 조건은 수정하지 않았다. `git diff --check`도 통과했다.

일반 회귀 실패는 `test_lycoris_algo_fixes.py::test_oft_output_rotation_matches_rebuilt_weight[case3-8]`, `[case3-256]` 두 건이다. stock 비교 경로의 설치된 `lycoris/modules/diag_oft.py:259`에서 비연속 텐서에 `.view()`를 호출해 실패한다. 변경한 두 구현 파일을 기준 커밋 `652446e1` 원본으로 읽는 격리 실행에서도 **0 passed / 2 failed / 0 skipped**, 같은 오류를 재현했다. 해당 테스트와 외부 패키지는 변경하지 않았다.

로그와 JUnit XML은 커밋에서 제외한 `.gcskip-test-tmp/`에 있다.

## GPU 측정 인계

실행 전에 `ANIMA_CKPT_SKIP_PROBE=1`을 설정하면 `output_dir/anima_ckpt_skip_probe.rank{process_index}.jsonl`에 append한다(`output_dir` 미지정 시 현재 폴더). 각 행은 `tokens`, `k`, `max_allocated`(bytes), `reserved`(bytes, 종료 시점), `time`(seconds)를 기록한다. 각 마이크로스텝 시작에 synchronize/peak reset, backward 후 synchronize/기록을 수행한다. 플래그가 없으면 원래 훅 그대로이므로 probe의 per-step 분기·토큰 계산·CUDA 호출·시계·파일 I/O가 없다. CUDA 호출은 CPU 테스트에서 모킹했다.

실측에서는 단별 피크와 device_used, alloc_retries, 손실/기울기, 첫 컴파일 비용을 확인해야 한다. probe의 동기화·JSONL I/O는 측정에 영향을 주므로 처리량 ABAB는 probe를 끈 조건에서도 비교해야 한다. 로그는 누적되므로 런별 output_dir을 구분한다. 설계의 단별 sweep과 채택 기준(피크 ≤23.3 GiB, device_used ≤30 GiB, retries 비증가, 중앙값 개선 >2.5%)은 이번 CPU 검증으로 입증되지 않았다.

## 검토 반영 (11-26)

- `assert_extra_args`의 skip 검증을 unsloth가 GC를 활성화하는 처리 뒤로 이동했다. GC=false + unsloth=true에서도 고정 N, 토큰 표와 N1/N2를 보존한다.
- 고정 N이 표의 마지막 숫자 k보다 크면 인자 검증에서 ValueError를 낸다. N2의 `num_blocks//2` 등 모델 수에 의존하는 상한은 prepare에서 검사한다. N1=N2라 HALF 구간이 비어 있으면 실제 마지막 구간인 `N1:all`을 기준으로 한다.
- k별 최초 안내는 INFO로 복구했다(위 최초 구현의 debug 안내 설명을 대체). 모델의 매 전환 로그는 DEBUG 그대로다. N1/N2 도움말은 이미 `--blocks_to_swap` 조합 거부를 명시하고 있었으며, 해당 옵션에 대해 “ignored”라고 안내하는 문구는 없었다.
- 추가 회귀 6사례 모두 수정 전에 실패를 확인한 뒤 구현했다. 기능 테스트는 17 passed이며, 기존 테스트의 비교 조건은 완화하지 않았다. 변경 파일은 `anima_train_network.py`, `tests/test_anima_ckpt_skip_blocks.py`, 이 보고서다.
- 같은 Python·CPU 전용 환경으로 세 묶음을 각각 새 프로세스에서 실행했다. 로그/XML은 `.gcskip-test-tmp/review-*`에 두고 커밋에서 제외한다. GPU 사용·실학습·push·워크트리 밖 파일 수정은 하지 않았다.

| 재검증 묶음 | passed | failed | skipped |
|---|---:|---:|---:|
| skip_blocks / speedups / ckpt_reuse_review (각 17 / 11 / 30) | 58 | 0 | 0 |
| 일반 회귀 14개 파일 | 984 | 2 | 0 |
| block_compile / ckpt_reuse (통과 각 67 / 39) | 106 | 0 | 41 |
| 재검증 합계 | 1148 | 2 | 41 |

실패 2건은 위에서 기준 커밋 재현까지 확인한 `test_oft_output_rotation_matches_rebuilt_weight[case3-8]`, `[case3-256]`이며, 이번에도 같은 외부 LyCORIS `diag_oft.py:259`의 `.view()` 오류였다. 스킵 41건도 모두 기존 `no bf16 backward on this CPU` 조건이다. 새 실패는 없고 `git diff --check`도 통과했다.
