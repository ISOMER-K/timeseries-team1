# Time Series Project — 디렉터리 구조와 관리 규칙

투구 2D pose 시계열 프로젝트 (Team1, "FML: From Motion to Location").
이 문서는 디렉터리 구조, 작업 규칙, 실행 방법을 정리한 것이다.
- 연구 내용 (사람용 인수인계): `handoff_human_ko.md`
- AI agent 용 상세 문서 (영어): `handoff_ai_en.md`
- 결과 폴더 설명 (파일·키): `results_README.md`
- 전달·복원 안내: `delivery_guide.md`
- 결정 기록: `decisions/D01`–`D07`
- 카메라 보정 근거 보충: `affine_before_after_comparison.md` (그림: `figures/`), `affine_validation_stats.md`
- 이름·파일 대응표 (설계 문서 약어 ↔ 우리 이름, Osawa ID, 팀 repo 파일): `mapping_tables.md`
- feature 검증 (다중공선성·Granger·유효성, 필수 feature 목록): `feature_validation_ko.md` (사람용), `feature_validation_ai_en.md` (AI용)

> **분석 범위: 우투수 Gerrit Cole 의 투구, 30fps 통일.** 이 파트(전처리 담당)의 역할은 Data preprocessing & Feature engineering 까지다.

## 관리 규칙 (팀장 지침)

1. **문서:** 모든 문서·instruction·지침은 `docs/` 에 둔다.
2. **데이터:** 모든 데이터(원본, 중간 결과, feature, label)는 `data/` 에 둔다.
3. **코드:** 코드는 `preprocessing/` 에 둔다. 데이터셋 설정 파일(`config_*.yaml`)과 `run_all.sh` 도 `preprocessing/` 에 둔다.
4. **수정·삭제:** 기존 파일을 수정하거나 삭제할 때는 **반드시 담당자 컨펌을 받은 뒤** 진행한다 (자기가 만든 결과 폴더를 지우거나 덮어쓰는 것도 포함). 새 파일 추가는 위 규칙에 맞는 위치라면 괜찮다.
5. **임시 파일:** 점검용 코드, 임시 결과 같은 작업 부산물은 `dummy/` 에 두고 깨끗하게 관리한다.
6. **언어:** 사람용 문서와 코드 설명(주석, docstring)은 한국어로 쓴다. 용어와 코드 이름은 영어 그대로 쓴다 (DTW, template, feature, release…). AI agent 용 인수인계 문서는 영어로 쓴다.

## 코드 구조

설정 파일 하나로 데이터셋을 정의하고 같은 코드로 돌린다 (keypoint 형식·파일 형식·프레임률이 달라도 됨).

```
(프로젝트 폴더)
├─ preprocessing/               코드 전부 (설정 파일, run_all.sh 포함)
│   ├─ config.py                    설정 기본값과 로더. 모든 시간 파라미터는 초 단위
│   ├─ config_gerrit_cole.yaml      주 설정 (출력: data/runs/gerrit_cole_v2, 30fps)
│   ├─ config_gerrit_cole_native60.yaml  (선택) 60fps 원본 해상도 이벤트 시각 보조 설정 — 30fps 통일로 주 결과에서는 끔
│   ├─ run_all.sh                   단계 1(영상 선별)부터 feature·RQ3 입력·검증·압축본까지 한 번에
│   ├─ run_pipeline.py              단계 1~8 실행 (--from N, --only N ...)
│   ├─ prepare_inputs.py            입력 준비: 원본 manifest + v2 ID(game_pk, pitch_uid) + label 표
│   ├─ skeletons.py                 keypoint 형식 → role 관절(throw/glove/lead/back) 매핑
│   ├─ io_adapters.py               manifest 표준화, NPZ/CSV/JSON/custom reader → 공통 clip 형식
│   ├─ ts_common.py                 run 폴더 경로, 저장·로더, DTW, phase label, 병렬 실행
│   ├─ s1_select.py                 단계 1: 영상 선별
│   ├─ s2_clean.py                  단계 2: 프레임률 통일(30fps) + 프레임 정제
│   ├─ s4_events.py                 단계 4: 이벤트 검출 (단계 3 보다 먼저 실행). BR = BR* (손목 속도 proxy)
│   ├─ s3_normalize.py              단계 3: 좌표 정규화 (카메라 보정 없음: A = A_uncal)
│   ├─ s5_ref_align.py              단계 5: 기준 클립 DTW 정렬 (DBA 초기값)
│   ├─ s6_quality.py                단계 6: confidence 요약, 측정 잡음 추정
│   ├─ s7_dba_align.py              단계 7: DBA template 생성과 재정렬 (template 함수는 RQ3 학습 game 용으로 재사용 가능)
│   ├─ s8_features.py               단계 8: feature bank + registry
│   ├─ rq3_inputs.py                RQ3 입력: cutoff 이전 frame 만으로 S/U/T/Q + prefix DTW
│   ├─ verify_lineage.py            데이터 계보 왕복 검증 (원본 → 정제 → 정규화 → 정렬 → feature)
│   ├─ compare_alignment.py         정렬 방법 비교 (DBA / 이벤트 구간 선형 / 전체 선형)
│   ├─ export_compact.py            공유용 압축 pose (pose_compact.npz)
│   ├─ rebuild_features.py          압축 pose 에서 큰 feature 배열 다시 만들기
│   ├─ restore_package.py           전달받은 조각(_transfer/)을 원래 구조로 복원
│   └─ feature_validation.py        feature 검증 (결과: data/runs/gerrit_cole_v2/feature_validation/, 설명: docs/feature_validation_ko.md)
├─ docs/
│   ├─ README.md, handoff_human_ko.md, handoff_ai_en.md, results_README.md, delivery_guide.md, mapping_tables.md,
│   │  affine_before_after_comparison.md, affine_validation_stats.md, feature_validation_ko.md, feature_validation_ai_en.md,
│   │  figures/ (카메라 보정 근거 affine_*.png, feature 검증 feature_*.png)
│   └─ decisions/D01~D07_*.md   결정 기록
├─ data/
│   ├─ raw/                     원본 keypoint NPZ 5,977개(keypoints/) + manifest.csv (수정 금지)
│   │                           ※ 공유본에는 없음. 단계 1부터 다시 돌릴 때만 pose 추출 담당의 GerritCole.zip 에서 넣는다
│   │   ├─ manifest_ids.csv     파이프라인 입력 manifest (원본 + ID + 구종 수정 + sha256)
│   │   └─ meta_v2/             팀이 준 v2 manifest, candidate_manifest, dataset_summary 사본
│   ├─ labels/                  labels_context.csv (zone·판정·볼카운트), label_audit_by_game.csv, label_audit.txt
│   └─ runs/gerrit_cole_v2/     ★ 결과 전체 (단계 1~8 중간 결과 포함, rq3_inputs, lineage_check, alignment_compare). 설명: docs/results_README.md
└─ dummy/                       ※ 전처리 담당 점검용. 공유본에는 포함하지 않음
    ├─ pack_transfer.py         전달용 조각 만들기 (내부 도구)
    ├─ test_generalization.py   다른 형식·fps 합성 데이터 시험
    ├─ test_train_games.csv     RQ3 training_only 경로 시험용 game 목록 (무작위 절반)
    └─ logs/run_all_v2.log      최종 실행 로그
```

## 실행

```bash
bash preprocessing/run_all.sh           # 단계 1(영상 선별) → … → 단계 8 → RQ3 입력 → 계보 검증 → 정렬법 비교 → 압축본 (약 5분)
                                        # (data/raw/manifest_ids.csv 가 없으면 prepare_inputs.py 를 먼저 자동 실행)
python preprocessing/rq3_inputs.py config_gerrit_cole.yaml --template-ids <학습 game CSV>   # split 확정 후 (training_only)
```

명령은 프로젝트 폴더에서 실행한다 (`preprocessing/` 안에서 `bash run_all.sh` 처럼 실행해도 된다). `run_pipeline.py` 는 `--from N`, `--only N ...` 를 지원한다. 실행 순서는 1 → 2 → 4 → 3 → 5 → 6 → 7 → 8.
필요 패키지: numpy, pandas, scipy, matplotlib, pyyaml.
**다시 실행하면 그 run 폴더의 결과를 덮어쓴다 → 컨펌 후 실행. 실험은 새 `dataset.name` 으로.**

## 새 데이터셋 추가하기

1. keypoint 파일을 `data/raw/<이름>/` 에 넣고 manifest CSV 를 만든다. 필수 열은 클립 ID 와 파일 경로뿐이다.
2. `preprocessing/config_gerrit_cole.yaml` 을 복사해 `preprocessing/config_<이름>.yaml` 을 만들고 `dataset.name`, `manifest_columns`(투구 ID, 경기 ID 포함),
   `file_format`, `keypoint_format`, `coord_units`, `y_axis`, `stage1.analysis_sets`, `stage7.member_query` 를 맞춘다.
   카메라 시점이 다르면 `stage8.rotation_cross`, `stage8.orient_center_deg` 를 다시 확인한다.
3. `python preprocessing/run_pipeline.py config_<이름>.yaml`. 결과는 `data/runs/<이름>/`.

설정 항목 전체와 기본값은 `config.py` 의 `DEFAULTS` 에 주석으로 설명되어 있다.

## 정리 기록 (2026-11-06, 컨펌 후 삭제)

예전 버전 결과와 보조 파일을 지웠다: `data/runs/gerrit_cole/`(직전 버전), `data/preprocessed/`, `data/quality/`,
`data/alignment_dba/`, `data/features/`, `pipeline/`, `align/`, `triage/`, `fetch_pitch_labels.py`,
`GerritCole_preprocessed_30fps/`(+ zip), `code_bundle/`, `bundle_tools/`, `cache/`, `examples/`, 이전 전달 zip, 회귀 비교 스크립트 2개.
발표 자료(`proposal_1_2_3_4_5_7.pptx`)는 지우지 않았다 (공유본에는 포함하지 않음).
- 카메라 보정을 하지 않은 근거: `docs/decisions/D01_affine_none.md` (예전 검증 + 2026-11-07 v2 재검증·전후 비교·단순 변환 시험), 그림·표 `docs/affine_before_after_comparison.md`, 예전 검증 전체 표 `docs/affine_validation_stats.md` (원래 코드·결과 파일은 삭제됨).
- 직전 버전과의 회귀 비교 결과는 `handoff_human_ko.md` 6-9절, `handoff_ai_en.md` §7.2 에 기록돼 있다 (비교 스크립트는 삭제됨).
