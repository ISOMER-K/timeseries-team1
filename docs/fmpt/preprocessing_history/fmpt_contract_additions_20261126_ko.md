# Notion 산출물 계약 보완 (2026-11-26 17시) — v6 결과 묶음에 새 파일 추가

기준: Notion [데이터 준비와 품질 점검] (cohort manifest · 측정 품질 · 재현 묶음), [03 · Feature·alignment·timing 처리 점검],
[코드 구현 현황과 인수인계] 표의 "Feature/alignment → 공통 framewise/summary feature, registry, mask, reference/path/time map".
기존 파일은 건드리지 않고 `data/delivery/yu_darvish_fmpt_v6_final/` 에 새 파일만 더했다. 구종 label 을 읽지 않았고 모델 성능도 보지 않았다.

## 1. 새 파일

| 파일 | 내용 | 만든 코드 |
|---|---|---|
| `features/fmpt_c9_framewise.npz` | **frame 단위 C9** (PKH→FS, 3,198 투구 · 81,188 frame) + **time map** (`t_sec`, `t_rel_sec`, `phase_u`), 원본 frame 번호, 보간 mask, 관절 최소 confidence. 투구 i 는 `offset[i]:offset[i+1]` | `fmpt_contract_extras.py` |
| `lineage.csv` | 투구별 원본 → 정제 → 정규화 → event → feature 경로. 원본 keypoint 파일 · **sha256 (원본 manifest 값과 직접 계산값 3,946/3,946 일치)**, 추출 version · run id, 영상 링크 · 해시, clean 파일 해시, pose.npz 행, origin · L · L_source, event index | 〃 |
| `run_metadata.json` | run 이름, config 전문 + sha256, **코드 파일별 sha256** (git commit 없음), Python · numpy · pandas 버전, seed 설명, 입력 파일 sha256 | 〃 |
| `qc/pose_quality_joint_phase_game.csv` | **관절(12) × 구간(onset→PKH, PKH→FS 4등분) × 경기** 측정 품질: valid · 보간 · 저신뢰(conf < 0.3) · spike · tracking 제거 비율, 보간 전 연속 결측 | 〃 |
| `qc/pose_quality_joint_phase_by_class.csv` | 위를 구종별로 요약 (선택 편향 점검용) — FF · SL 차이 거의 없음 (보간 PKH→FS 마지막 구간 0.8% 둘 다) | 〃 |
| `qc/pose_quality_pitch_flags.csv` | 투구별 자동 이상 신호: tracking switch 위험, 화면 밖 관절, scene cut, 검출 실패, 잘림, s2 제거 · 보간 비율, PKH→FS 최대 frame 간 이동(torso/frame)과 그 관절 | 〃 |
| `label_mapping.csv` | 원천 구종 → 분석 class (FF→FF, ST→SL), 수, 근거 (D-008), 쓰지 않은 구종 (SI 1,156 · FC 611) | 〃 |
| `features/fmpt_c9_shape_dtw.npz` | 정렬 후보 B: train 경기 · 구종 가림 평균 reference 에 DTW (끝점 고정, band 0.25). `warp_phase` = 각 점에 대응한 원래 phase | `fmpt_alignment_compare.py` |
| `features/fmpt_c9_shape_abs_time.npz` | 정렬 후보 C: PKH 후 실제 시간 0–0.9 s (31점), FS 이후는 비움 | 〃 |
| `features/alignment_reference_train.npz` | reference (32×9) · 채널 scale — train 메인 1,066 투구 (112 경기), label 안 읽음 | 〃 |
| `qc/alignment_path_diagnostics.csv` · `alignment_compare_summary.txt` · `alignment_compare_locked.json` | DTW path 점검 (정체 · 반복 · band 경계 · phase 편차), 후보 비교, 고정 파라미터 | 〃 |
| `features/fmpt_c9_registry_extras.csv` | 위 framewise · DTW · 실제 시간 feature 27행 registry (Notion 필수 열) | — |

검증: framewise 에서 다시 만든 @PKH · @FS 값과 32점 궤적이 기존 bank 와 **3,198/3,198 일치**.

## 2. 정렬 후보 비교 결과 (03 · 사전 고정 값, label 없음)

| | A linear (현재 bank) | B DTW | C 실제 시간 |
|---|---|---|---|
| 측정 안정성: train 경기 반반 평균 궤적 차이 (작을수록 안정) | 0.100 | 0.062 | 0.124 |
| train 투구 간 분산 (정렬이 지우는 변이) | 0.449 | 0.214 | 0.637 |
| 미래 의존성 (구간 안) | 각 점 = 주변 두 frame | 각 점이 PKH→FS 전체에 의존 | 각 점 = 그 시각까지 (인과적) |
| timing | M5 로 따로 보존 | index 가 초가 아님 (`warp_phase` 로만) | 모양과 섞임 |
| reference 의존 | 없음 | train 구성에 의존 | 없음 |

- DTW path: frame 정체 비율 중앙값 19% (95% 50%), 한 frame 에 reference 점 최대 16개, **band 경계에 닿은 투구 21.8%** (절단 의심), phase 이동 평균 0.05.
- A 와 B 의 같은 점 값 상관 0.83–0.93.
- **전처리 쪽 권고 (확정은 분석 담당)**: 주 = A. DTW 는 안정적이지만 투구 간 차이를 절반 이상 지워 구종 신호도 지울 수 있고, train 구성에 의존하며, timing 해석이 어렵다. B · C 는 같은 투구 · 같은 split 의 민감도 후보로 제공 (Notion §3 "하나만 자동 채택하지 않음").
- 보정(affine) 전후 비교는 5절에서 따로 함. camera view 가 전부 unknown 이라 view 별 품질은 못 봄.

## 3. 확인이 필요한 수정 (기존 파일이라 승인 후 진행)
1. `features/fmpt_c9_registry.csv` 의 `coordinate_system` 열이 아직 "unit = stance torso length" 로 되어 있다. v6 부터 크기 기준은
   "투구 자기 torso (준비 자세, 없으면 자기 PKH)" 다 (B7). 73행 문구 수정 + 생성 코드 `fmpt_feature_bank.py` 의 같은 문구 수정.
   새 registry_extras 에는 이미 맞는 문구로 적었다.
2. 결과 묶음 `README_ko.md` · 인수인계 문서 2개 · 수정 후보 문서에 위 새 파일과 결과 반영.

## 4. 그대로 남은 한계
- 영상 무작위 표본 눈 검수: 원본 영상이 작업 공간에 없어 못 함 (FS 의심 투구 20개만 확인). `lineage.csv` 의 `video_link` 로 분석 담당이 볼 수 있다.
- 주자 상태: PickleBot 에 없음 (statsapi 로 추가 가능).

## 5. 카메라 보정(affine) 전후 비교 (11/26 17:40 추가)

- 방법: 보정 없는 v6 (none) 와 같은 투구 · 같은 이벤트 · 같은 QC 로 좌표만 보정한 run 2개를 새로 만들어 비교 (구종 label 안 읽음, train 메인 1,066 투구).
  - `S`: 팀 기본 방식 — 경기마다 준비 자세 평균을 template 에 맞추는 affine, template = 전체 경기 평균 (test 경기 포함). run `yu_darvish_fmpt_v6_affS`
  - `S_trainT`: 같지만 template 을 train 경기로만 (새 옵션 `stage3.affine_template_games_file`, 기본값 없음 = 원래 동작). run `yu_darvish_fmpt_v6_affS_trainT`
- 코드: `preprocessing/fmpt_affine_compare.py`, 결과 `qc/affine_compare_summary.txt` · `affine_compare_features.csv` · `affine_compare_skeleton.csv`,
  민감도용 feature `features/sensitivity_affine_S_trainT/` (scalar · shape · 누수 점검 · 경기별 변환표).

| 지표 | none | S | S_trainT |
|---|---|---|---|
| 변환 적용 경기 | — | 157/159 | 157/159 |
| 파이프라인 split-half (보정에 안 쓴 투구 반쪽): 경기 간 차이 감소 | — | held-out −2.4% · 전체 −7.9% · 최악 −62.5% → **기준 미달** | −2.6% · −8.1% · −62.1% → **미달** |
| 경기 간 분산 비율 @PKH (보정에 안 쓴 시점, 낮을수록 카메라 차이 작음) | 0.336 | 0.328 | 0.328 |
| 경기 간 분산 비율 @FS | 0.346 | 0.348 | 0.348 |
| feature 변화량 (|Δ| / 경기 안 SD, 중앙값 · 최대) | — | 0.13 · 0.68 (throw_elbow@PKH) | 0.13 · 0.64 |
| skeleton 왜곡 (뼈 길이 비 변화) | — | 1% 이내 | 1% 이내 |
| 누수 점검 L1 · L2 | 3,198/3,198 | 3,198/3,198 | 3,198/3,198 |

- 해석: 보정은 뼈 비율을 거의 안 바꾸고(왜곡 작음) 일부 각도 값을 투구 간 차이의 최대 0.68배만큼 바꾸지만, **경기(카메라) 간 차이는 줄이지 못했다**
  (@PKH −2%, @FS 변화 없음, split-half 기준 미달 — 예전 파이프라인 결과와 같은 결론).
- fit 범위: S 는 test 경기 포함 template + 경기 안 모든 투구 → transductive. S_trainT 도 각 경기 변환은 그 경기 투구로 맞추므로 per-game transductive (label 없음, PKH 이전 준비 자세만 사용).
- **권고: 주 = none 유지**, S_trainT 는 민감도로만 (Notion §4 "transductive 는 별도 표시"). 확정은 분석 담당 (B15).
