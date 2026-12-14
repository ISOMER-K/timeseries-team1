# 최종 재분할 전처리 snapshot

[English](README.md) | [한국어](README_KR.md)

cm 브랜치가 최종 모델링에 사용한 `cueto_v3/`, `darvish_v11_st_vs_sl/`의 전처리 코드·config·인수인계를 보존했습니다. 전처리 담당자의 v11 통일본은 상위 `../preprocessing/`에 있습니다.

두 snapshot은 변경된 train 경기로 단계 4의 정상 범위를 다시 맞추고 단계 3과 전달 묶음을 재생성할 때 사용했습니다. 일부 코드·config·run 이름이 통일본과 다릅니다. 같은 이름의 파일도 이 차이를 확인하지 않고 공통화하지 않았습니다.

각 폴더의 `CHANGES_v3_split_ko.md`에 원본 실행·표본 변경 기록이 있습니다. snapshot 내부는 원래 `preprocessing/`, `env/`, `data/` 구조를 따르며 필요한 실제 `data/`는 Git에 포함하지 않습니다. 원본의 `dummy/` 환경 파일은 `env/`로 옮기고 이를 읽는 Bash 경로만 조정했습니다.

이번 통합에서 해당 snapshot의 전체 데이터 재생성을 실행하지 않았습니다. 원래 전달된 clean·split·보조 registry 등이 있어야 실행할 수 있습니다.
