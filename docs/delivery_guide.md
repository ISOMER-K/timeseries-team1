# 전달·복원 안내 — 전처리 + feature engineering 전체 결과 (v2, 30fps, 경기 단위 affine 보정)

대화로 보낼 수 있는 파일은 한 개당 30MB 이하이고, 컴퓨터에 한 번에 쓸 수 있는 양은 100MB 이하라서,
전체 결과(약 1.6GB)를 조각으로 나눠 `_transfer/` 에 저장했다. **받은 뒤 한 번 복원**하면 원래 프로젝트 구조가 된다.

## 1. 복원 (한 번만)

프로젝트 폴더(`affine 버전`, 이 `docs/` 의 상위 폴더)에서 명령 프롬프트 또는 Anaconda Prompt 를 열고:

```
python preprocessing/restore_package.py
```

- `_transfer/zips/*.zip` 21개를 풀고, `_transfer/` 안의 `*.partNNofMM.npz` 조각 50개를 원래 npz 7개로 합친다
  (`pose.npz`, `features_ts.npz`, `features_ts_nosmooth.npz`, `features_aligned_dba.npz`, `features_release_window.npz`, RQ3 `Q.npz` 2개).
- 만든 쪽에서 같은 절차로 복원해 5,491개 파일이 원본과 같은 것을 확인했다.
- 조각이 빠지면 "조각 n/m 개만 있음" 으로 멈춘다 → 빠진 조각만 다시 받으면 된다.
- 복원을 확인한 뒤 `_transfer/` (약 1.5GB)는 지워도 된다. OneDrive 폴더라면 동기화 용량에 주의.
- 필요: Python 3 + numpy (Anaconda 기본 포함).

## 2. 복원 후 구조

```
affine 버전/   (프로젝트 폴더)
├─ preprocessing/                코드 *.py, config_*.yaml, run_all.sh (run_all.sh = 단계 1 영상 선별부터 끝까지 한 번에)
├─ docs/                         README(구조·규칙), handoff_human_ko.md(사람용), handoff_ai_en.md(AI용), results_README.md(결과 파일·키 설명),
│                                 delivery_guide.md(이 문서), mapping_tables.md, decisions/D01–D07, 발표 자료
└─ data/
    ├─ labels/                   zone·판정·볼카운트 label, 경기별 zone 분포
    ├─ raw/manifest_ids.csv      파이프라인 입력 manifest (원본 + game_pk·pitch_uid + 구종 수정 + 파일 hash)
    ├─ raw/meta_v2/              팀이 준 v2 manifest, candidate_manifest, dataset_summary
    └─ runs/gerrit_cole_v2_affine/  ★ 결과 전체
         ├─ s1_selection.csv          단계 1 영상 선별 (6,131개 유지/제외, 사유)
         ├─ clean/ (5,389개)          단계 2 프레임 정제 (영상별: 픽셀 좌표, 평활 전 좌표, 원본 재표집 좌표, confidence, 제거 사유)
         ├─ s2_summary.csv            정제 통계
         ├─ s4_events.csv             단계 4 이벤트 (onset, PKH, FS, BR*)
         ├─ pose.npz, pose_compact.npz, s3_summary.csv   단계 3 정규화 좌표 (5,043 투구, affine 보정 A + 보정 전 A_uncal)
         ├─ s3_game_calibration.csv, s3_validation.csv, s3_method_score.json   경기별 affine 변환, 보정 검증
         ├─ s5_ref_align/, quality/, alignment_dba/      단계 5~7 기준 정렬, 품질, DBA 정렬
         ├─ features/                 단계 8 feature (시계열 96개 + mask, 평활 전 버전, 정렬축 + time map,
         │                             release 직전 구간, 요약 295열, registry) + rq3_inputs/
         ├─ lineage_check/            계보 왕복 검증 (11개 항목 모두 통과)
         └─ alignment_compare/        정렬 방법 비교
```

(복원 직후에는 최상위에 `_transfer/` 도 있다 — 확인 후 지워도 된다.)

파일별 내용과 배열 키는 `docs/results_README.md`, 연구 맥락은 `docs/handoff_human_ko.md` 6절을 본다.

## 3. 다시 만들기

원본 keypoint(`GerritCole.zip` 의 `keypoints/`, `manifest.csv`)를 `data/raw/` 에 넣고 `bash preprocessing/run_all.sh` (약 5분, `data/runs/gerrit_cole_v2_affine/` 를 덮어씀).
압축 좌표(`pose_compact.npz`)만 있을 때는 `python preprocessing/rebuild_features.py config_gerrit_cole.yaml` 로 큰 feature 배열을 다시 만들 수 있다
(평활 전 버전 제외, 값은 원본과 아주 조금 다름).

## 4. 전달 조각 만드는 쪽 (참고)

`dummy/pack_transfer.py` 가 코드·문서·표를 zip 으로, `clean/` 을 zip 16개로, 큰 npz 를 투구 단위로 나눈 `*.partNNofMM.npz` 로 만든다
(조각마다 `_split_meta` 에 행 단위·투구 단위·공통 키 구분을 기록 → `restore_package.py` 가 그대로 합침).
