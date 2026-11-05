# 기존 Gerrit Cole 전처리 완료 자료

기존 GerritCole_preprocessed_30fps 이중 폴더에서 전처리 데이터만 내용 변경 없이 옮겼습니다.
이번 폴더 정리는 재전처리가 아닙니다.

- `pose_30fps.npz`: 5,036개 투구의 전처리 좌표·시간·품질 정보. 프로젝트 `preprocess/pose_io.py`로 읽습니다.
- `tables/`: 선별·정제·이벤트·정규화 표와 원래 manifest. 이벤트 표는 `s3_events.csv`·`s3_interval_ranges.csv`, 정규화 표·요약은 `s4_summary.csv`·`s4_validation.csv`·`s4_method_choice.json`입니다.
- `figures/`: 기존 이벤트·구간 시간·DTW 점검 PNG
- `dtw/`: 기존 DTW 요약·경로·로그
- `SOURCE_README.md`: 전달 당시 자료 설명 원문. 현재 파일명은 이 README를 기준으로 확인합니다. 과거 실행의 로그·분석 메타정보에도 당시 파일명이 남아 있습니다.

tables의 manifest는 이 완료본과 함께 받은 메타정보입니다. 현재 `data/extracted`의 100개 추출 표본과 동일한 입력이라는 뜻은 아닙니다.
기존 proposal용 관절 각도 그림·표는 `analysis/GerritCole_FF_2022_23_proposal`에 있습니다.
