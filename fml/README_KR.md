# FML 보존 코드

[English](README.md) | [한국어](README_KR.md)

FML(From Motion to Location)은 투구 동작과 공의 최종 도착 위치 사이의 관계를 분석한 이전 연구입니다. zone·안/밖·위치 관계 분석과 예측 코드를 FMPT 구종 분류 코드에서 분리했습니다.

- `analysis/`: jihye 브랜치의 RQ1/RQ2, 선수별 후속 분석과 cm 브랜치의 `rq3_modeling/`.
- `preprocess/`: 프로젝트 초기에 사용한 전처리 코드·설정·테스트.
- `preprocessing/`: yjh 브랜치에 남아 있는 이후 FML 전처리·feature 코드.
- `timeseries_pipeline/`, `configs/`: cm 브랜치의 공통 실행 기반. 당시 FML adapter의 미완료 상태와 차단 조건을 보존합니다.
- `results/`: kdh 브랜치의 RQ3 결과 해설 notebook과 입력 안내.

각 하위 README와 과거 코드에는 당시 경로·자료 버전이 남아 있습니다. 이 폴더는 확보된 코드와 연구 기록을 보존하는 범위이며, 사라진 FML 구현의 복원과 전체 과거 실험의 재검증은 수행하지 않았습니다. 현재 FMPT 실행은 이 폴더에 의존하지 않습니다.

위치 분석·예측과 구종 분류를 혼동하지 않도록, 초기 FML 폴더에 들어 있던 Darvish FF–ST 분할 코드는 `../fmpt/modeling/legacy_splits/`로 이동했습니다. 사용한 원본 버전은 [파일별 source manifest](../docs/integration/source_files.csv)에 있습니다.
