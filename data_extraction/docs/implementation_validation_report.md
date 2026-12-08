# MLB Pitch Dataset v2 validation and operations report

검증일: 2026-10-30

> 2026-10-31 원격 실제 MLB 파일럿은 이후 별도로 수행했다. 실제 200투구 조인, 13개 Zone 분포, 2개 영상 GPU pose smoke, catalog 스냅샷 검증 및 준비도 결과는 [원격 실제 파일럿 보고서](remote_actual_pilot_2026-10-31.md)를 참조한다. 아래 기록은 2026-10-30 실행 당시의 결과다.

## 실행 환경

- 프로젝트 내부 Miniconda 환경: `./ts_env`
- Python 3.12.16, PyArrow 26.0.0, Pandas 3.0.6, NumPy 2.5.4, pytest 9.1.1
- 재현 정의: `environment.yml`
- 원본 영상, NPZ, checkpoint를 대상으로 한 쓰기 작업은 하지 않음.

## 테스트 결과

| 검증 | 결과 |
|---|---:|
| 전체 `timeseriesdataset/tests` | 71 passed, 0 failed, 0 skipped |
| PyArrow CLI end-to-end 통합 | 1 passed, 0 failed, 0 skipped |
| Python compileall | 통과 |
| 실제 StatsAPI smoke | 2경기 feed 구조 파싱 성공, 실제 투구 ID 매칭 1건 성공 |
| 실제 영상 decode/pose 추출 | 실행 불가: 프로젝트에 동영상/checkpoint가 없고 `ffmpeg`, PyTorch, OpenCV, Transformers, Ultralytics, PyAV가 환경에 없음 |

실행한 주요 명령:

```bash
conda create --prefix ./ts_env python=3.12 pyarrow pandas numpy pytest -y --quiet
./ts_env/bin/python -m compileall -q timeseriesdataset
./ts_env/bin/python -m pytest -q timeseriesdataset/tests
./ts_env/bin/python -m pytest -s -q timeseriesdataset/tests/test_v2_pyarrow_cli_integration.py
```

통합 테스트는 임시 경로에 합성 Picklebot Parquet 13행 및 Statcast CSV 13행을 직접 쓰고, 다음 CLI 경로를 실제 서브프로세스로 실행한다.

```text
metadata --source <picklebot_synthetic.parquet> --output <dataset> --batch-size 4
enrich --dataset-root <dataset> --cache-only
enrich --dataset-root <dataset> --offline --statcast-csv <statcast_synthetic.csv>
enrich --dataset-root <dataset> --cache-only                  # 재실행
enrich --dataset-root <dataset> --offline --statcast-csv ...  # 재실행
validate --dataset-root <dataset>
report --dataset-root <dataset> --output <synthetic_report.json>
extract --dataset-root <dataset> --dry-run
```

실제 Parquet 파일 읽기/쓰기를 수행했으며 StatsAPI PBP 캐시는 오프라인 합성 feed를 사용했다. 두 번씩 enrichment한 뒤에도 catalog 13 pitches, 13 video assets, 13 labels, 13 physics rows, 26 joins가 유지됐고 label 및 join 중복·손실은 없었다. `validate`는 schema, primary key, pitch 외래 키를 모두 확인했다. Catalog 버전 폴더와 CURRENT 포인터도 생성됐고, 파일 교체 중 두 번째 교체를 강제로 실패시킨 테스트에서 기존 두 파일이 모두 복구됐다.

## 합성 데이터 결과

- Picklebot metadata: 13행. `play_id`만 있는 각 pitch의 `game_pk`는 cache된 PBP에서 복원됐다.
- StatsAPI PBP: 13/13 투구 연결. `atBatIndex` 0–12가 검증된 연속 sequence에서 `at_bat_number` 1–13으로 변환됐다.
- Statcast CSV: 13/13 `matched_crosschecked` (검증 조인율 100%). CSV에는 `playId`가 없으므로 play-ID exact 조인율은 0%이며, game/at-bat/pitch/pitcher 조합을 PBP 복원 정보와 대조한 결과를 별도 표시한다.
- Zone 분포: 원본 코드 1–9, 11–14 각각 1행. Zone 10을 생성하거나 대체하지 않았다.
- Catalog 검증 행 수: pitches 13, video_assets 13, labels 13, pitch_physics 13, venues 0, joins 26, review_queue 0.
- `extract --dry-run`: catalog에서 13개 video target을 골랐으며 네트워크·모델·GPU 추론은 시작하지 않았다.

## 연구 준비도 및 QC 결과

통합 report에 만든 단일 pose-only 표본은 NPZ의 COCO-17 배열과 timestamp/PTS를 실제로 검사했다.

| 단계 | 표본 수 | 의미 |
|---|---:|---|
| `raw_ready` | 1 | 완료 상태이며 읽을 수 있는 로컬 NPZ |
| `analysis_ready` | 1 | pose/time축이 유효하고 측정됨. QC review도 별도 표시해 일반 시계열 분석에 유지 |
| `zone_analysis_ready` | 13 | 유일하게 검증된 Statcast 조인과 유효 Zone |
| `pre_release_ready` | 0 | 수동 검증 release event 및 통과한 temporal 경계 증거 없음 |

- QC 결정: pass 0 (0%), review 1 (100%), reject 0 (0%); QC 판정 미기록 0.
- 사유: `camera_view_unknown` 1, `tracking_id_switch_risk_unknown` 1.
- 측정 실패: 0. 카메라/추적 상태 미상은 pose 측정 실패로 합산하지 않았다.
- Report의 `schema_validity.status`는 `valid`, `research_readiness.status` 및 호환 `validation_status`는 `partial`이었다. 구조상 유효한 Parquet이라는 사실을 연구/예측 표본 준비 완료로 표시하지 않는다.

## 실제 MLB StatsAPI smoke

공개 StatsAPI schedule을 `2025-06-01`로 조회한 뒤 첫 두 경기 `777677`, `777678`의 Play-by-Play를 가져왔다. 두 응답은 `allPlays` 목록을 포함했고 각각 256개, 266개의 투구 이벤트로 파싱됐다. `777678` 첫 투구 `b039e23b-3036-38e7-a657-d1a0543be461`의 `atBatIndex=0`은 `at_bat_number=1`로 변환됐으며, 현재 `match_statcast_pitch` 함수가 `game_pk_play_id` 기준 `matched_exact`로 동일 투구를 돌려줬다.

기본 sandbox 요청은 DNS 차단으로 실패했으나, 사용자 요청에 따른 승인된 읽기 전용 네트워크 재시도는 성공했다. 외부 원본 feed는 `/private/tmp` 아래 임시 캐시에 저장했고 프로젝트 데이터에는 넣지 않았다.

## 변경된 운영 동작

- `validate`의 import 경로를 바로잡아 실제 Parquet schema/PK/FK 검증을 수행한다.
- Multi-table metadata/enrichment/backfill 출력은 `catalog_versions/<generation>/`에 버전별 스냅샷을 만든 뒤 `catalog_versions/CURRENT.json`으로 활성 버전을 기록한다. 미변경 Parquet은 hard link를 사용한다.
- 교체 중 오류가 나면 transaction journal의 백업으로 기존 파일을 복구한다. 포인터 교체 직전/직후 중단은 다음 v2 catalog read 또는 `validate`에서 구세트 복구/활성 세트 복구로 마무리한다.
- Report는 `schema_validity`와 `research_readiness`를 분리한다. `validation_status`는 호환 필드로 남기되 `ready`/`partial`/`not_ready`만 내며 schema validity를 뜻하지 않는다.
- Report는 actual NPZ timestamps/PTS와 COCO-17 array shape를 확인해 단계별 준비도를 계산한다. QC pass/review/reject 비율 및 사유, 카메라 미상, 추적 위험 미상, measurement failure를 별도로 센다.

## 실행하지 않은 항목

실제 영상 2–5개 decode/pose smoke는 테스트 샘플이나 모델 artifact가 프로젝트에 없고, 현재 `ts_env`에 영상/GPU 추론 runtime도 설치되지 않아 실행하지 않았다. 전체 GPU 추출은 실행하지 않았다. 사용자의 실제 영상과 RT-DETR/ViTPose checkpoint를 지정한 inference 환경에서 별도 소규모 smoke가 필요하다. 이 환경에서 외부 Statcast CSV 수집도 시도하지 않았으며, 검증은 오프라인 import 경로를 사용했다.

프로젝트 루트에는 `.git` 디렉터리가 없어 `git diff --check`는 실행할 수 없다. 변경 파일은 Python compileall 및 전체 테스트로 검증했다.
