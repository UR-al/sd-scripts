# 캡션과 태그 파일 처리

`backend/sd_scripts` 폴더에서 학습기에 쓰는 Python으로 실행합니다. 아래는 Windows의 `venv_t214` 환경 예시입니다. 도움말을 확인할 때는 모델을 불러오지 않습니다.

```powershell
.\venv_t214\Scripts\python.exe -m finetune.make_captions_by_git --help
.\venv_t214\Scripts\python.exe -m finetune.make_captions --help
.\venv_t214\Scripts\python.exe -m finetune.tag_images_by_wd14_tagger --help
```

## 실행 전에 확인할 내용

| 도구 | 이미지별 기본 출력 | 필요한 항목 |
|---|---|---|
| GIT | `.caption` | `--model_id`가 가리키는 GIT 모델과 프로세서 |
| BLIP | `.caption` | `--caption_weights`로 지정한 BLIP 체크포인트와 `bert-base-uncased` 토크나이저 |
| WD14 | `.txt` | 선택한 태거의 가중치와 태그 목록. `--onnx`는 ONNX와 ONNX Runtime, 기본 방식은 TensorFlow 필요 |

모델 파일이 로컬에 없으면 도구가 다운로드를 시도할 수 있습니다. 실제 추론은 도구와 환경에 따라 GPU를 사용할 수 있습니다.

- 기존 캡션이 있으면 기본적으로 덮어씁니다. 원래 파일을 보존하려면 원본과 다른 `--caption_extension`을 지정하세요. 예를 들어 `.caption`을 보존하고 새 태그를 `.txt`에 쓸 수 있습니다. 확장자는 점을 포함해 입력합니다. 학습 설정의 `caption_extension`도 실제로 읽을 파일에 맞추세요.
- WD14의 `--append_tags`는 기존 태그를 유지하고 새 태그를 추가합니다. `--output_path`로 JSON 또는 JSONL을 지정하면 파일마다 태그를 쓰지 않고 결과를 한곳에 저장합니다.
- 같은 폴더의 `a.jpg`와 `a.png`는 모두 `a.txt`에 쓰게 됩니다. GIT·BLIP·WD14는 이런 충돌이나 입력 이미지와 같은 출력 경로를 발견하면 모델을 읽기 전에 중단합니다. 파일 이름에서 확장자 앞부분을 구별하거나 폴더를 나누세요. WD14의 JSON·JSONL은 이미지 경로 전체를 사용하므로 두 이미지를 함께 저장할 수 있습니다.
- 읽지 못한 이미지는 경로와 오류를 기록하고 건너뜁니다. 예전에 만든 캡션은 남아 있을 수 있으므로 오류가 난 파일의 캡션 유무만으로 이번 성공 여부를 판단하지 마세요.

## 워커와 배치 크기

`--max_data_loader_n_workers`를 생략하면 직접 읽습니다. 0을 지정하면 메인 프로세스의 DataLoader가 읽고, 1 이상이면 별도 워커가 읽습니다. Windows에서는 새 프로세스를 시작하는 비용이 있어 작은 폴더는 직접 읽기가 더 빠를 수 있습니다. 비교 시 같은 이미지와 같은 배치 크기를 쓰고 모델 다운로드 시간은 제외하세요.

GIT와 BLIP의 워커는 이미지를 읽고 변환합니다. 모델은 부모 프로세스가 불러옵니다. BLIP는 실행 위치를 바꾸지 않으며 상대 이미지 경로와 로컬 가중치 경로는 명령을 실행한 폴더를 기준으로 찾습니다. 기존 스크립트 옆에 있던 가중치도 찾을 수 있습니다.

WD14는 손상 파일만 있는 묶음을 추론에 넘기지 않습니다. 고정 배치 ONNX 모델에서 유효한 이미지가 부족하면 입력 크기를 맞춘 뒤 실제 이미지의 결과만 기록합니다. 동적 배치 모델에는 유효한 행만 전달합니다.

## 태그 이름 바꾸기

WD14의 `--tag_replacement`는 쉼표로 원래 이름과 새 이름을 구분하고 세미콜론으로 규칙을 나눕니다. PowerShell에서는 전체 규칙을 작은따옴표로 묶습니다.

```text
--tag_replacement 'blue_sky,sky;red_flower,flower'
```

이름 안에 쉼표나 세미콜론이 있으면 `\,`와 `\;`로 표기합니다. `--remove_underscore`를 쓰면 밑줄이 공백으로 바뀐 뒤의 이름을 지정합니다. CSV와 JSON 태그 목록 모두 일치하는 이름만 바꿉니다.

## 메타데이터로 합치기

`finetune.merge_captions_to_metadata`는 기본적으로 `.caption`을, `finetune.merge_dd_tags_to_metadata`는 `.txt`를 읽습니다. 하위 폴더까지 합칠 때는 `--recursive --full_path`를 함께 사용하세요. 누락된 캡션이 있다면 먼저 해당 파일을 확인하세요.
