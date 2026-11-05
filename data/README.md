# 자료 관리

## extracted: 받은 추출 결과

`extracted/<자료명_버전>/`에 영상에서 추출한 관절 좌표·신뢰도·시간·품질 정보를 보관합니다.
manifest와 NPZ의 상대 경로가 유지되도록 받은 폴더 전체를 옮깁니다.
파일을 골라 합치거나 같은 이름의 새 버전을 덮어쓰지 않습니다.

**현재 checkout에는 `extracted/picklebot_pose_dataset_compact/`가 있습니다.** 이 공유본의 README는 성공 영상 100개를 기록하며, `keypoints/`에 NPZ 100개와 `clip_manifest.csv`가 있습니다. 약 3,000개 포심 코호트와는 구분하고, 새 자료를 받으면 manifest·NPZ 파일 수·버전을 다시 확인해 여기에 기록합니다.

## preprocessed: 전처리 완료 결과

`preprocessed/<자료명_버전>/`에 좌표 정제·이벤트·정규화·시간 정렬 결과를 보관합니다.
압축 NPZ, `tables/`, 전처리 점검용 `figures/`, `dtw/` 등이 해당합니다.
전처리 코드·설정·테스트는 프로젝트 최상위의 `preprocess/`에 있으므로 자료마다 복사하지 않습니다.

**현재 checkout에는 `preprocessed/GerritCole_30fps_v1/`도 있습니다.** 해당 README에는 기존 Cole 투구 5,036개의 전처리 자료라고 적혀 있으며, 위 추출 100개를 새로 처리해 만든 자료는 아닙니다. 이 숫자가 이번 연구의 유효 포심 표본 수라는 뜻도 아닙니다. 사용할 때 입력 표본·버전·처리 조건·location label 연결을 확인합니다.

전처리 점검 그림은 해당 자료의 `figures/`, 분석 그림은 프로젝트 `analysis/<결과명>/figures/`에 저장합니다.
과거 로그·해시 메타정보의 경로는 당시 기록으로 보존했습니다.
