# FMPT 코드 안내

[English](README.md) | [한국어](README_KR.md)

같은 투수의 구종을 PKH→FS의 2D pose로 구분하는 연구입니다. 최종 비교는 Darvish FF–ST·FF–SL·ST–SL, Cueto FF–SL·FF–SI·SL–SI입니다. 원천 ST와 SL을 하나의 구종으로 합치지 않습니다. 예전 v9 FF–ST 전달본의 `pitch_class=SL`은 당시 sweeper 표기이며, 해당 실험의 원천 label은 ST입니다.

| 폴더 | 포함 내용 |
| --- | --- |
| `preprocessing/` | yjh 브랜치의 v11 통일 전처리·feature 코드 |
| `env/` | 통일본의 투수별 환경 설정 |
| `experiments/` | FS 검수·affine·품질·정렬 등 방법 선택의 근거 실험 |
| `verification/` | 팀원이 수행한 v9/v10과 v11 비교 script 및 결과 |
| `preprocessing_replay/` | 최종 재분할에 맞춘 코드 snapshot |
| `analysis/` | jihye 브랜치의 최종 RQ1/RQ2·context 분석과 분할·결과 |
| `modeling/` | cm 브랜치의 RQ3·진단·보고서와 그림 script |

통일본 CLI 예시는 저장소 루트 기준입니다.

```powershell
python fmpt/preprocessing/run_pipeline.py fmpt/preprocessing/config_yu_darvish_fmpt_v6.yaml --only 1 2 4 3
```

위 명령은 실제 입력 자료가 있어야 실행됩니다. 통일본의 전체 순서는 [원본 제출 안내](../docs/fmpt/preprocessing_source/README_ko.md), 경로 대응과 최종 분할 차이는 [재현 안내](../docs/reproduction_KR.md)에 있습니다. [verification](verification/)의 ‘값 차이 0’은 팀원이 저장한 비교 기록이며 이번 통합에서 외부 자료로 재실행한 결과가 아닙니다.
