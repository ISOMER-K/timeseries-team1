# FMPT 전처리 + feature engineering 제출 코드 (v11 통일본)

작성 2026-12-11 · 담당 염준호 (FMPT 전처리 · feature)

## 한 줄 요약
다르빗슈 · 쿠에토 · 게릿 콜의 모든 구종 비교를 **v11 코드 하나**로 만든다.
예전에 v9 · v10 코드로 만든 결과(다르빗슈 FF-ST · FF-SL, 쿠에토 FF-SL)를 v11 로 다시 만들어 대조했고, 값이 **완전히 같다** (`verification/`).

## 폴더 구성
| 경로 | 내용 |
|---|---|
| `preprocessing/` | 기본 실행 코드 (작업 저장소 파일 그대로 복사. 실행 스크립트 3개만 `source dummy/` → `source env/` 경로 한 줄 수정) |
| `preprocessing/run_pipeline.py`, `s1`–`s8`, `config.py`, `io_adapters.py`, `skeletons.py`, `ts_common.py` | 공통 파이프라인. FMPT 는 단계 1 → 2 → 4 → 3 만 사용 (s5–s7 은 import 때문에 포함) |
| `preprocessing/fmpt_*.py` | FMPT feature 계산 · 묶음 생성 (v11) |
| `preprocessing/fmpt_v11_run_*.sh` | 투수별 실행 스크립트 (비교 하나를 처음부터 끝까지) |
| `preprocessing/config_*.yaml` | 투수별 설정 |
| `env/*_env.sh` | 실행 스크립트가 읽는 투수별 설정 (입력 경로 · 비교 구종 · 투수 ID). 계산 코드 아님 |
| `experiments/` | 발표에 쓴 실험 · 최종 방법을 정한 근거 실험 (아래 표) |
| `verification/` | v9 · v10 결과와 v11 재실행 결과 대조 스크립트 + 결과 3개 |
| `code_manifest_sha256.csv` | 파일별 해시 |
| `requirements.txt` | 사용한 Python · 패키지 버전 |

데이터(keypoint, manifest, split 등)는 포함하지 않는다. 저장소 루트에 `data/` 를 두고 실행한다.

## 처리 순서
1. **2D pose 정리** (`run_pipeline.py --only 1 2 4 3`)
   - 1 투구 선별 → 2 정리 (저신뢰 · 튀는 좌표 제거, 짧은 결측만 보간, 30 fps) → 4 이벤트 (PKH · FS) → 3 정규화 (투구별 몸통 길이)
2. **feature bank** (`fmpt_feature_bank.py`): PKH→FS 구간의 C9 (관절 각도 8 + 손목-골반 거리), 32점 궤적, 걸린 시간
3. **FS 규칙 고정** (`fmpt_fs_rule.py`): FS→BR* 60–282.057 ms, 발목 높이 < 0.10
4. **납품 묶음** (`fmpt_delivery_package_v11.py` → `fmpt_contract_extras_v11.py` → `fmpt_plan_contract_*` → QC · 맥락 변수 · 변형 → `fmpt_v11_finalize.py`)

## 투수별 실행 명령 (저장소 루트에서)
### 다르빗슈
```
python preprocessing/run_pipeline.py preprocessing/config_yu_darvish_fmpt_v6.yaml --only 1 2 4 3   # 기준값 고정용 v6 run
python preprocessing/fmpt_locked_stages.py preprocessing/config_yu_darvish_fmpt_v9.yaml data/runs/yu_darvish_fmpt_v6 s1
python preprocessing/run_pipeline.py preprocessing/config_yu_darvish_fmpt_v9.yaml --only 2
python preprocessing/fmpt_locked_stages.py preprocessing/config_yu_darvish_fmpt_v9.yaml data/runs/yu_darvish_fmpt_v6 s4
python preprocessing/run_pipeline.py preprocessing/config_yu_darvish_fmpt_v9.yaml --only 3
bash preprocessing/fmpt_v11_run_darvish.sh FF ST <bank 이름> <출력 폴더 이름>
bash preprocessing/fmpt_v11_run_darvish.sh FF SL <bank 이름> <출력 폴더 이름>
bash preprocessing/fmpt_v11_run_darvish.sh ST SL <bank 이름> <출력 폴더 이름>
```
- split 은 창민 split v2 에서 과거 FML test 15경기를 뺀 것 (`fmpt_split_check.py` 로 development_games.csv 생성).

### 쿠에토
```
python preprocessing/fmpt_pbp_to_pitch_feed.py <mlb_feed 폴더> data/raw_cueto/meta/cueto_statsapi_pitch_feed.csv 456501
python preprocessing/run_pipeline.py preprocessing/config_johnny_cueto_fmpt_r1.yaml --only 1 2 4 3   # split 만들기 전
python preprocessing/fmpt_build_split_provisional.py <r1 bank> <manifest> <split 폴더> <label>       # 임시 split
python preprocessing/run_pipeline.py preprocessing/config_johnny_cueto_fmpt_r2.yaml --only 1 2 4 3
bash preprocessing/fmpt_v11_run_comparison.sh FF SL <bank 이름> <출력 폴더 이름>
bash preprocessing/fmpt_v11_run_comparison.sh FF SI <bank 이름> <출력 폴더 이름>
bash preprocessing/fmpt_v11_run_comparison.sh SL SI <bank 이름> <출력 폴더 이름>
```

### 게릿 콜 (2016–19, FF vs SI)
```
python preprocessing/fmpt_build_inputs_cole.py
python preprocessing/run_pipeline.py preprocessing/config_gerrit_cole_fmpt_1619_r1.yaml --only 1 2 4 3
FMPT_CLASSES=FF,SI python preprocessing/fmpt_build_split_provisional_v2.py <r1 bank> <manifest> <split 폴더> <label>
python preprocessing/run_pipeline.py preprocessing/config_gerrit_cole_fmpt_1619_r2.yaml --only 1 2 4 3
bash preprocessing/fmpt_v11_run_cole_1619.sh FF SI <bank 이름> <출력 폴더 이름>
```

## 실험 코드 (`experiments/` 와 기본 코드 안)
| 무엇 | 코드 | 쓰인 곳 |
|---|---|---|
| 선형 32점 vs DTW 정렬 비교 | `preprocessing/fmpt_alignment_compare.py` (실행 스크립트가 자동 실행 → `qc/alignment_compare_summary.txt`) | 발표 Appendix A07, 정렬 방법 결정 |
| 구종별 자세 추출 품질 요약 | `experiments/fmpt_pose_quality_by_class_summary.py` (입력: 각 납품 폴더 `qc/pose_quality_joint_phase_by_class.csv`) | 발표 Appendix A08 |
| FS 자동 검출 vs 사람 영상 판독 | `experiments/fmpt_fs_review_sl_sample.py` (표본 + 판독 도구, `fs_review/fs_review_tool.html` 사용) → `experiments/fmpt_fs_review_eval.py` (집계) | FS 규칙 결정 (D-012 · D-015) |
| 카메라 보정(affine) 전후 비교 | `experiments/fmpt_affine_compare.py` | 보정 대신 투구별 몸통 길이로 맞추기로 한 결정 (D-017) |
| 구종별 수량 · 섞인 요인 · FS 진단 | `experiments/fmpt_support_table.py` | 초기 데이터 판단 (T01) |
| 누수 점검 · feature 품질 판정 | `preprocessing/fmpt_contract_extras_v11.py` · `fmpt_feature_qc.py` (실행 스크립트가 자동 실행) | 데이터 신뢰성 확인 |

`experiments/` 코드는 기본 코드의 모듈(`ts_common`, `skeletons` 등)을 불러오므로 저장소 루트에서 `PYTHONPATH=preprocessing python experiments/<파일>.py ...` 로 실행한다.
A08 표 재현 예: `python experiments/fmpt_pose_quality_by_class_summary.py "Darvish FF vs ST=data/delivery/yu_darvish_fmpt_v9_final/ff_vs_st:FF,SL" "Cueto FF vs SL=data/delivery/johnny_cueto_fmpt_v2/ff_vs_sl:FF,SL" ...`

## v11 통일 확인 결과 (`verification/`)
| 비교 | 예전 코드 | 결과 |
|---|---|---|
| 다르빗슈 FF-ST | v9 | 투구 · split · 포함 여부 · feature · 32점 궤적 · 모델 입력 행렬 값 차이 0 |
| 다르빗슈 FF-SL | v9 | 차이 0, 파일까지 동일 |
| 쿠에토 FF-SL | v10 | 차이 0, 파일까지 동일 |

다르빗슈 FF-ST 만 표기 차이 2개 (값은 같음):
- 스위퍼 표기: 예전 `SL` (D-008, SL class 로 사용) → v11 `ST`. 정답 숫자(class_id 0/1)는 같다.
- v11 에 `include_main_same_season` · `include_main_same_game` 열이 추가된다.

## 알아둘 점
- 쿠에토 · 게릿 콜 split 은 임시(provisional)다. 정식 split 은 창민 담당.
- 실행 스크립트는 몇몇 보조 파일을 이전 납품 폴더에서 복사한다 (`yu_darvish_fmpt_v8_final/features/fmpt_c9_registry_extras.csv`, `yu_darvish_fmpt_v9_final/ff_vs_sl/contract/reader_example.py` 등). 처음부터 다시 돌리려면 이 파일도 `data/delivery/` 에 있어야 한다.
- 정규화 기준 · 품질 기준 · 구간 정상 범위는 모두 train 경기로만 정했다. FS 이후 프레임을 잘라도 feature 값이 그대로인지 매번 확인한다 (leakage 0).
