# 외부 입력 자료

[English](README.md) | [한국어](README_KR.md)

최종 영상·pose 배열·전처리 전달본·checkpoint는 외부 자료로 관리합니다. 팀원이 제공한 입력 버전과 최종 경기 분할을 사용해야 하며, 저장소의 예전 Cole 예시 자료를 FMPT 최종 입력으로 대체하지 않습니다.

RQ1/RQ2는 원본 전달 ZIP을 인자로 읽습니다. 파일명과 명령은 [`fmpt/analysis/README.md`](../fmpt/analysis/README_KR.md)에 있습니다.

RQ3 데이터 로더는 다음 구조를 기대합니다. 기본값은 이 `data/` 폴더이며, 다른 위치를 사용하면 `FMPT_DATA_ROOT`를 그 부모 폴더로 지정합니다.

```text
<FMPT_DATA_ROOT>/
├─ extracted/darvish_v9/data/delivery/yu_darvish_fmpt_v9_final/
│  ├─ ff_vs_st/
│  └─ ff_vs_sl/
└─ work/
   ├─ darvish_v11_st_vs_sl/data/
   │  ├─ delivery/yu_darvish_fmpt_v11_st_vs_sl/
   │  └─ raw/meta_v2/statsapi/darvish_statsapi_pitch_feed.csv
   └─ cueto_v3/data/
      ├─ delivery/johnny_cueto_fmpt_v3_ff_vs_sl/
      ├─ delivery/johnny_cueto_fmpt_v3_ff_vs_si/
      ├─ delivery/johnny_cueto_fmpt_v3_sl_vs_si/
      └─ raw_cueto/meta/cueto_statsapi_pitch_feed.csv
```

각 delivery의 `pitch_table.csv`, `features/`, `contract/matrices/`, `contract/matrices_A8_pkh_fs/`와 원본 representation manifest를 유지합니다. 모델링의 추가 진단은 원본 shape·variant 배열 등 더 많은 입력을 사용할 수 있습니다. `python -m fmpt check --require-data`는 주요 모델 입력의 파일 존재를 확인하며 모든 보조 실험의 schema·수치 검증을 대신하지 않습니다.

전처리는 `fmpt/preprocessing/config_*.yaml`과 `fmpt/env/`의 경로를 따릅니다. 최종 재분할 snapshot은 자체 폴더의 기존 `data/` 구조를 따릅니다. 입력의 차이는 [재현 안내](../docs/reproduction_KR.md)에 정리했습니다.

기존 main의 추출 예시·Cole 완료본은 해당 원본 commit과 팀원 브랜치의 Git history에 남아 있습니다. 통합본의 현재 파일 목록에서는 제외했으며, 원본 kdh checkout의 로컬 자료는 변경하지 않았습니다.
