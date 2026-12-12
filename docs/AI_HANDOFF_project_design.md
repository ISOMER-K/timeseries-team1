# AI handoff: 2D 투구 시계열 연구 설계와 feature 후보

> 기준일: 2026-11-06. 새 세션의 agent가 이 문서만 받아도 연구 목적, 확정된 방향, 확인된 코드 상태, 팀이 보고한 데이터 정보와 남은 결정을 구별할 수 있도록 작성했다. [설계 요약](project_design.md)과 [설계 설명](project_design_detailed.md)은 방향과 이유를 빠르게 확인할 수 있는 문서다. 이 문서는 새 약 3,000개 코호트의 실제 값이 확인되기 전에 품질 기준 수치·최종 feature·모델 구조까지 확정하지 않는다.

## 다음 담당자와 AI agent가 이 문서를 이어 쓰는 방법

이 문서는 처음 설계를 설명하는 데서 끝나지 않는다. 준호의 전처리·feature 작업에서 확인한 사실과 선택이 지혜의 RQ1·RQ2, 창민의 RQ3으로 **이유와 증거까지 함께 전달되도록** 계속 갱신한다. 담당자가 바뀔 때마다 새 agent가 이전 대화에 접근할 수 있다고 가정하지 않는다. 새 agent가 문서와 실제 파일만 읽고 작업을 이어갈 수 있어야 한다. 아래는 문서 작성과 인수인계의 공통 규칙이다. **이 규칙 자체가 파일 수정·commit·push 권한을 부여하지는 않는다.** 담당자의 실제 작업 지시와 사용자의 최신 지시를 먼저 확인한다.

### 1. 문서와 실제 파일의 역할

| 문서·파일 | 주로 누가, 무엇을 확인하나 | 언제 갱신하나 |
| --- | --- | --- |
| [루트 `README.md`](../README.md) | 처음 온 팀원이 문서·코드·데이터의 위치와 시작 경로를 찾는다. | 문서 진입점이나 폴더 구조가 바뀌었을 때. |
| [설계 요약 `project_design.md`](project_design.md) | 팀원과 리더가 연구 질문, 합의한 원칙, 단계별 큰 흐름을 빠르게 확인한다. **현재 설계의 짧은 기준 문서**다. | 연구 범위·주 target·작업 순서 같은 큰 결정이 바뀌었을 때. 실행 로그를 추가하지 않는다. |
| [설계 설명 `project_design_detailed.md`](project_design_detailed.md) | 팀원이 방법을 선택한 이유, 대안의 비교 기준, RQ별 해석 범위를 예시와 함께 이해한다. | 사람이 이해해야 할 분석 방법이나 중요한 결정의 근거가 바뀌었을 때. |
| [측정 품질·평가 계획 `measurement_quality_and_evaluation_plan.md`](measurement_quality_and_evaluation_plan.md) | GT가 없는 pose의 QC, camera·occlusion, zone label, game 분리와 RQ 결과의 적용 범위를 확인한다. | Pilot 비교 기준이나 측정·평가의 해석 범위가 바뀌었을 때. 실제 결과는 근거와 함께 연결한다. |
| [팀 작업 체크리스트 `team_execution_checklist.md`](team_execution_checklist.md) | 각 담당자가 자기 순서, 현재 상태, 다음 담당자에게 넘길 산출물과 완료 조건을 확인한다. | 실제 산출물을 확인한 뒤 상태와 링크를 갱신한다. 착수만으로 완료 표시하지 않는다. |
| **이 AI handoff** | 새 agent가 이전 대화 없이도 설계·검증된 상태·코드와의 차이·열린 선택·단계 간 입력을 복원한다. | 확인 상태나 중요한 결정이 바뀌면 근거와 함께 갱신한다. 상세 작업 기록의 링크를 연결한다. |
| `docs/handoff_<stage>_<topic>.md` 형태의 **단계별 인수인계** | 다음 담당자가 먼저 짧은 진행 요약을 읽고, 필요한 경우 같은 파일의 상세 기록으로 실행·검증 근거를 확인한다. | 담당 단계의 결과가 다음 단계에 전달될 때 만든다. 이름은 예시이며 기존 기록이 있으면 먼저 갱신한다. 길면 사람용 요약과 기술 기록을 나누어 서로 연결한다. |
| `preprocess/README.md`, `analysis/README.md`, `data/README.md` | 담당자가 **현재 코드의 사용법과 자료 위치·버전**을 확인한다. | 코드 동작이나 자료 상태가 바뀌었을 때. README의 기존 코드 설명을 연구 설계로 격상하지 않는다. |
| 기존 연구계획서·related work | 선행연구와 초기 논의의 배경을 확인한다. | 현재 설계와 직접 충돌하는 설명이 생기면 정정하고 최신 설계로 연결한다. 초기 아이디어 전체를 확정된 지침으로 바꾸지 않는다. |
| 코드·설정·데이터·결과 파일 | 실제 구현과 실행 증거를 확인한다. | 문서가 대신하지 않는다. 문서에서 정확한 경로·버전·실행 조건으로 연결한다. |

**읽는 순서:** 새 팀원은 루트 README → 설계 요약 → 팀 작업 체크리스트에서 전체 흐름과 자기 역할을 찾는다. 방법의 이유가 필요하면 설계 설명을, 측정·평가의 점검 기준이 필요하면 측정 품질·평가 계획을, 이전 담당자의 실제 결과가 필요하면 단계별 인수인계를 읽는다. AI agent는 여기에 이 문서와 실제 코드·데이터 확인을 더한다. 같은 내용을 모든 문서에 복사하지 말고, 각 문서에는 그 독자가 필요한 결론을 적고 근거가 있는 파일로 연결한다.

#### 사람이 읽을 인수인계는 이렇게 쓴다

단계별 인수인계의 **첫 부분은 다음 담당자가 빠르게 읽을 수 있는 요약**으로 쓴다. 먼저 `무엇을 맡았는가 → 실제로 어디까지 끝났는가 → 어떤 결정을 왜 내렸는가 → 다음 담당자는 무엇부터 하면 되는가`를 순서대로 적는다. 한 화면에서 핵심 상태를 파악할 수 있게 짧은 문단·작은 표·필요한 예시를 쓰고, 긴 feature 목록·명령 로그·중간 계산은 뒤의 상세 기록이나 산출물 링크로 보낸다. 이 요약은 [설계 요약](project_design.md)을 단계별로 다시 복사한 문서가 아니라 **이번 작업에서 실제로 달라진 상태와 다음 단계에 미치는 영향**을 전달하는 글이다.

- **완료와 미확인을 구분한다.** 예를 들어 “원본 timestamp를 저장하도록 코드를 수정함”과 “여러 game의 투구에서 DTW 이전 시계열을 복원해 검증함”은 다른 상태다. 표본 수를 쓸 때는 입력 자료·필터·고유 pitch/game의 기준을 붙인다. 팀이 보고한 값, 직접 확인한 값, 계획한 목표치를 섞지 않는다.
- **결정은 이유와 함께 적는다.** `game_pk` 사용, affine 선택, feature 제외처럼 다음 단계에 영향을 주는 선택에는 비교한 대안, 주요 결과, 채택 이유와 남은 한계를 간단히 붙인다. 구체적인 수치·그림·결정 기록은 링크한다. 아직 열린 선택은 결과를 지어내지 않고 누가 어떤 비교로 결정할지 적는다.
- **다음 사람이 바로 움직일 수 있게 쓴다.** 사용할 입력 파일과 버전, 다음 단계가 읽을 출력, 첫 작업, 필요한 검증을 적는다. “분석 진행” 대신 “어느 manifest의 어떤 ID와 feature 파일을 연결해 무엇을 확인할지”처럼 시작점을 준다. 경로는 다른 PC에서도 찾을 수 있도록 repository 기준으로 적는다.
- **읽는 부담을 줄인다.** RQ와 관련된 결론부터 설명하고, `A_uncal`, `BR*`, prefix DTW 같은 용어는 처음 나올 때 한 문장으로 뜻과 제한을 밝힌다. 관측된 2D pose와 실제 3D biomechanics, zone 중앙점과 공의 실제 통과 좌표를 혼동하게 쓰지 않는다. 표와 그림에는 비교 단위·축·단위·표본 수를 표시한다.
- **중복을 관리한다.** 합의된 원칙이 바뀌면 설계 요약, 선택 이유가 바뀌면 설계 설명, 진행 상태와 산출물이 바뀌면 체크리스트, 재현에 필요한 세부사항이 바뀌면 이 AI handoff와 단계별 상세 기록을 갱신한다. 한 문서의 새 문장이 다른 문서의 오래된 주장과 충돌하지 않는지 검색한다.

요약의 시작 예시는 다음과 같다. 숫자와 상태는 실제 확인 후 채우며, 빈칸을 추정값으로 메우지 않는다.

> **Stage 0·1 → RQ1 인수인계:** 사용한 자료는 `[manifest 링크·버전]`이며, `[기준]`을 통과한 고유 투구·game 수는 `[검증된 수]`다. 원본 시간축과 DTW mapping의 복원 검사는 `[검사 결과 링크 또는 미실행]`이다. 정규화·affine의 선택은 `[채택안과 한 줄 이유]`이며 보정 전 결과도 `[경로]`에 남겼다. RQ1 담당자는 먼저 `[feature 파일]`의 `pitch × aligned time × feature`와 mask를 읽고 `[첫 검증]`을 수행한다. `[미결정 사항]`은 `[비교 방법]`으로 결정한다.

**출처가 충돌하면:** 담당자의 최신 직접 지시를 확인하고, 합의된 연구 원칙과 열린 결정은 이 문서 및 설계 문서에서 확인한다. 코드와 README는 현재 구현의 증거이며 이전 연구계획서·related work는 배경 자료다. 실제 데이터가 설계 전제와 다르면 **설계가 자동으로 바뀌는 것이 아니다.** 관찰 결과, 영향을 받는 RQ, 대안과 비교 근거를 기록해 팀과 결정한다. 열린 구현 선택까지 옛 문서의 예시대로 강제하지 않는다.

### 2. 파일을 어디에 두고 어떻게 연결하나

| 파일 종류                   | 기본 위치·원칙                                                                                                                                           |
| --------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 설계·결정·인수인계 Markdown | `docs/`. 긴 실행 기록은 주제별 파일로 두고 이 문서에서 연결한다. `docs/dummies/`는 주제 확정 전 기록이므로 현재 결정의 출처로 사용하지 않는다.           |
| 새로 전달받은 추출본        | `data/extracted/<자료명_버전>/`에 원래 manifest·NPZ 구조와 출처를 보존한다.                                                                              |
| 전처리 완료본               | `data/preprocessed/<자료명_버전>/`에 입력 버전·설정·처리 결과·QC를 연결한다.                                                                             |
| 전처리 코드·설정·테스트     | `preprocess/`. 분석 코드·설정·테스트는 `analysis/`에 둔다.                                                                                               |
| 분석 표·그림·로그           | `analysis/<결과명_버전>/`처럼 어떤 자료·조건의 결과인지 알 수 있는 폴더에 둔다.                                                                          |
| 일회성 변환·점검 파일       | 작업용 임시 위치에서 관리하고, 필요한 결과만 정식 위치로 옮긴다. 이미 있는 자료나 결과 폴더를 덮어쓰거나 다른 담당자의 임시 파일을 임의로 지우지 않는다. |

문서에는 가능하면 **repository 기준 상대 경로**와 클릭 가능한 링크를 사용한다. 다른 팀원의 PC에서만 유효한 절대 경로, 원본 데이터의 임시 위치, 실행할 수 없는 명령만 남기지 않는다. 데이터가 아직 전달되지 않았다면 존재할 것 같은 파일명을 만들어 적지 말고 `미확인`과 확인할 담당자를 쓴다. 여러 버전이 있으면 어느 입력으로 어느 결과를 만들었는지 연결하고 기존 결과를 덮어쓰지 않는다. 큰 표나 배열을 Markdown에 복사하는 대신 버전이 있는 실제 산출물과 요약 수치를 링크한다.

### 3. 작업 시작 시: 이전 agent의 주장을 그대로 믿지 말고 확인한다

1. 현재 요청 범위, [체크리스트](team_execution_checklist.md)의 자기 담당 단계, 이 문서의 관련 RQ 절과 직전 단계의 산출물 계약을 읽는다. 기존 작업 상태와 Git 변경 사항을 확인해 다른 사람의 수정 내용을 덮어쓰지 않는다.
2. 실제 전달된 manifest·NPZ·결과 파일과 코드·설정의 **경로, 버전, 날짜, 해시 또는 식별 가능한 run ID**를 확인한다. 팀이 전달한 schema 목록, 오래된 문서, `sample/`은 새 코호트의 실제 값이나 완료 증거가 아니다.
3. `pitch_uid`–`video_id`–`game_pk` 연결, 구종·zone 분포, QC·event·timestamp·DTW 산출물 등 자기 단계에 필요한 입력을 작은 표본에서 직접 검사한다. 전 단계가 보고한 수량·계산 결과와 다르면 차이를 기록한다.
4. 설계와 코드가 다른 지점을 목록으로 만들고 **합의된 원칙 / 데이터 후 결정할 선택 / 담당자 재량의 구현** 중 어디에 속하는지 구분한다. 원칙을 조용히 바꾸거나 열린 선택을 현재 코드 방식으로 자동 확정하지 않는다.
5. RQ2 결과가 RQ3 feature나 cutoff에 쓰일 가능성이 있으면, zone label 탐색 전에 RQ3 평가용 game을 고정했는지 먼저 확인한다. 고정하지 않았다면 이미 본 RQ2 label 결과를 RQ3 후보 선정에 사용하지 않는다. 사용했다면 같은 game에서 얻은 RQ3 성능을 독립 평가로 주장하지 않는다.

문장마다 **정보의 상태**를 분명히 한다. `합의한 설계`는 앞으로 따라야 할 원칙, `팀이 보고함`은 파일에서 아직 확인하지 않은 정보, `파일·코드에서 확인함`은 읽어서 확인한 현재 상태, `실행·검증 완료`는 명령과 결과가 남은 사실, `가설·후보`는 아직 선택되지 않은 안이다. `구현함`과 `품질 검증을 통과함`도 다르다. 예를 들어 “`game_pk` 필드가 있다고 팀이 보고했다”와 “전달본에서 `game_pk`의 결측·충돌을 확인해 group split에 사용했다”는 별개의 문장으로 적는다.

### 4. 작업 중: 다음 사람이 결정을 재현할 수 있게 남긴다

- **자료와 표본:** 사용한 자료·코드·설정 버전, 필터 전후의 고유 pitch/video/game 수, 라벨·QC 결측과 제외 이유를 기록한다. 같은 투구의 복수 영상을 독립 표본으로 세지 않는다.
- **변환과 feature:** 원본 frame/time에서 정제·정규화·DTW·feature까지 이어지는 경로, 좌표계·단위·mask·event 정의, `A`/`A_uncal`, full/prefix variant를 기록한다. `BR*` 같은 proxy를 실제 ball release로 바꿔 부르지 않는다.
- **선택과 대안:** affine, DTW 기준, 품질 cutoff, feature, RQ2 통계량, RQ3 cutoff·모델·지표 등 결과가 달라지는 결정은 **질문 → 후보 → 비교할 같은 표본·group → 사전 판단 기준 → 수치·그림 → 채택 이유 → 제외한 대안 → 남은 한계**로 적는다. 이 문서 §10의 결정 기록 양식과 연결한다. 실패한 후보와 null 결과도 남긴다.
- **검증:** 실제 실행한 명령, 입력/출력 경로, 사용한 환경·버전, 통과/실패한 확인 항목과 대표 사례를 기록한다. 실행하지 않은 테스트는 `미실행`이라고 적는다. 한두 예시의 그림은 전체 코호트 품질을 증명하지 않는다.
- **RQ3 평가 경계:** training/validation/held-out game ID와 고정 시점, reference·normalization·feature selection의 fit 범위, 평가 game label을 본 적이 있는지 기록한다. RQ1 전체 코호트 설명 결과와 RQ3 학습 game에서 재계산한 후보를 구분한다. Full-sequence DTW·event·affine 정보를 잘라 만든 값을 prefix-only 결과로 표시하지 않는다.
- **해석 한계:** 2D broadcast pose의 관측 결과와 실제 3D biomechanics·의도한 목표 위치·인과적 제구 효과를 구분한다. 관측한 13-zone과 실제 plate 통과 좌표도 구분한다.

작업 중 발견한 새로운 아이디어는 `후보`로 기록하고 그 근거·필요 데이터·검증 방법을 붙인다. 아직 실험하지 않은 아이디어를 채택된 설계나 유의한 결과처럼 적지 않는다. 담당자가 pilot을 통해 정할 수 있는 수치·기법은 충분히 비교하되, 연구 질문·주 target·평가의 독립성처럼 팀이 합의한 방향을 바꿀 때는 이유를 공유하고 결정 결과를 문서화한다.

### 5. 다음 담당자에게 넘기기 전 문서 갱신 순서

**담당 작업의 문서 갱신을 지시받았을 때**, 다음 순서로 한 번에 맞춘다.

1. 실제 산출물과 검증 기록을 먼저 확인한다. 아직 없는 데이터·실험·성능 숫자는 채워 넣지 않는다.
2. [체크리스트](team_execution_checklist.md)의 담당 단계에 상태와 실제 산출물 링크를 적는다. 완료 여부가 애매하면 `진행 중` 또는 `검토 중`으로 둔다.
3. 이 문서의 **현재 checkout 상태, 결정, 코드–설계 차이, 다음 단계 입력** 중 변한 부분을 갱신한다. 오래된 설명을 남겨 새 설명과 충돌하게 하지 않는다. 상세 기록이 길면 단계별 handoff로 분리하고 이 문서에 링크와 핵심 결론을 남긴다.
4. 단계별 인수인계의 첫 부분에 **사람이 읽을 진행 요약과 다음 첫 작업**을 적고 상세 근거로 연결한다. 합의한 연구 원칙·작업 순서가 바뀌었다면 [설계 요약](project_design.md)을 고친다. 사람이 이해해야 하는 방법·판단 근거가 바뀌었다면 [설계 설명](project_design_detailed.md)도 고친다. 코드 동작·자료 위치가 바뀌었다면 해당 README도 고친다. 단순 실행 로그 때문에 모든 문서를 다시 쓰지는 않는다.
5. 새 세션의 agent가 링크를 따라가며 **입력 → 처리 → 결과**를 재현할 수 있는지 확인한다. Markdown 상대 링크, 한국어 UTF-8, 표·수식·경로, 문자 깨짐을 점검한다. PDF·Office 자료를 새로 읽어야 한다면 우선 MarkItDown으로 별도 Markdown을 추출하고 누락을 확인한다.
6. 변경한 파일, 완료한 검증, 남은 결정과 다음 담당자가 **처음 실행할 일**을 팀에 짧게 알린다. 문서가 최신 상태라는 이유만으로 commit·push나 다른 담당자의 파일 변경을 임의로 진행하지 않는다.

팀원이 자신의 AI agent에게 일을 맡길 때는 **구현과 문서 갱신을 함께 요청 범위에 넣어야 한다.** 이 문서를 읽는 것만으로 agent가 파일을 수정할 권한을 얻지는 않는다. 다음 요청문은 담당 단계와 실제 권한에 맞게 바꿔 쓸 수 있다.

> 이번 담당 작업은 `[단계·범위]`다. 먼저 `docs/team_execution_checklist.md`와 `docs/AI_HANDOFF_project_design.md`의 해당 절, 이전 담당자의 산출물·상세 handoff를 읽고 실제 파일로 상태를 확인해라. 합의된 설계와 현재 코드의 차이를 확인하되 열린 선택은 pilot 근거로 결정해라. 요청한 작업 범위 안에서 구현·검증하고, 작업이 끝나면 체크리스트·AI handoff·필요한 단계별 상세 기록 및 관련 README를 실제 결과에 맞게 갱신해라. 완료·미완료·미검증과 다음 담당자가 읽을 파일·첫 작업을 구분해 남겨라. 합의된 연구 원칙을 바꿔야 하면 근거와 대안을 먼저 팀에 공유해라. 별도 지시 없이 commit·push하지 마라.

### 6. 단계별 상세 handoff에 쓸 항목

상세 기록이 필요한 담당자는 아래 틀을 자신의 단계에 맞춰 사용한다. **첫 두 절은 사람용 요약**, 그 아래는 재현과 다음 agent의 작업을 위한 상세 기록이다. 길어지면 두 문서로 나눠 서로 링크한다. 모든 항목을 억지로 채우지 말고 해당하지 않는 항목은 이유를 적는다. 문장만 긴 기록보다 **경로·수치·결정 근거가 연결된 기록**을 우선한다.

```markdown
# [단계와 주제] 작업 인수인계

> 담당자 · 갱신일 · 현재 상태(진행 중/검토 중/완료) · 다음 담당자

## 이번 작업은 어디까지 끝났나
- 요청받은 일, 확인된 완료 결과, 진행 중·미검증 사항을 3~5문장으로 요약
- 이 결과가 RQ1/RQ2/RQ3 중 어디에 쓰이는지와 핵심 산출물 링크

## 다음 담당자가 먼저 할 일
- 사용할 입력 파일·버전과 첫 검증 또는 실행 작업
- 이번 단계에서 확정한 선택 한두 가지와 이유, 아직 결정하지 않은 사항

## 입력과 표본
- 입력 파일·manifest·코드·설정의 경로와 버전/run ID
- pitcher/pitch type, 고유 pitch/video/game 수, label·QC coverage, 제외 이유
- 팀이 보고한 내용과 직접 확인한 내용을 따로 표시

## 구현과 산출물
- 바뀐 코드·설정, 실행 명령, 출력 파일·schema·단위·시간축
- pitch_uid/video_id/game_pk 연결, 좌표계·event·DTW·mask·cutoff 관련 계약
- 다음 단계가 실제로 읽을 파일과 최소 사용 예시

## 선택한 방법과 근거
- 열린 후보, 비교 기준·같은 표본/group, 결과 표·그림 링크
- 채택한 방법, 제외한 대안, 원래 설계와 달라진 점과 합의 상태

## 검증과 해석 범위
- 실제 실행한 검사와 결과, 실패·미실행 검사
- 재현 가능한 명령·출력 경로, 남은 측정·통계·leakage 위험
- 말할 수 있는 결론과 아직 말할 수 없는 결론

## 후속 작업의 상세 조건
- 앞의 첫 작업을 끝냈다고 판단할 기준과 필요한 추가 입력
- 미결정 항목의 담당자·결정에 필요한 비교, 확인이 필요한 링크
```

**준호 → 지혜:** 원본–정제–정규화–DTW를 실제로 왕복 추적한 결과, feature registry와 framewise/투구별 파일, valid/interpolated mask, `game_pk`·camera·event QC, affine·DTW 선택 근거와 제외 투구 수를 넘긴다. 지혜가 `pitch × aligned time × feature`를 바로 만들 수 없으면 Stage 0·1의 인수인계가 끝난 것이 아니다.

**지혜 → 창민:** RQ1의 game 동일 비중 주 결과와 sensitivity analysis, RQ2의 training game에서 확인한 zone 관련 후보·효과크기·불확실성·null 결과, 투구별 signed deviation과 timing, RQ3용 고정 split과 label 사용 범위를 넘긴다. 전체 자료를 본 RQ2 설명 결과와 RQ3 후보 선정에 실제 사용한 학습 game 결과를 분리한다. 작은 *p*값이나 큰 분산만을 feature 채택 명령으로 전달하지 않는다.

**창민 → 다음 담당자:** 13-zone label mapping, held-out game ID와 사용 횟수, cutoff·S/U/T/Q 입력의 실제 계산 가능 시점, training-only fit/selection, 비교한 baseline·모델, 같은 평가 투구의 성능 차이·불확실성, 실패한 class/game과 online 확장의 전제까지 남긴다. 성능 표만 있으면 새 agent가 leakage나 static–temporal 비교의 공정성을 판단할 수 없다.

**인수인계 완료 확인:** 이전 대화를 모르는 agent가 (1) 무엇이 설계이고 무엇이 검증된 결과인지 구별하고, (2) 실제 파일·명령으로 입력과 산출물을 찾고, (3) 핵심 선택의 이유와 대안을 설명하고, (4) 다음에 할 첫 작업과 미정인 결정을 말할 수 있어야 한다. 하나라도 문서로 확인할 수 없으면 handoff에 해당 정보나 정확한 링크를 보강한다.

> **구현 우선순위:** 이 문서와 [설계 요약](project_design.md)의 **합의한 연구 원칙과 결정 절차가 목표**다. `preprocess/`·`analysis/` 코드 및 해당 README는 **현재 구현과 그 한계의 증거**이지 상충하는 설계를 덮어쓰는 지시가 아니다. 아래의 feature·모델·threshold 후보를 모두 의무로 해석하지 않는다. 다음 agent는 기존 출력을 그대로 연구 결과로 사용하기 전에 아래 설계–구현 차이를 확인한다. 실제 데이터가 설계의 전제를 깨면 비교 근거와 영향을 기록해 프로젝트 리더·팀과 결정한다.

### 다음 AI agent의 해석 규칙

1. **담당 작업을 시작할 때** [팀 작업 체크리스트](team_execution_checklist.md)에서 자기 단계의 산출물과 완료 기준을 확인하고, 이 문서의 해당 설계 절과 기존 코드의 실제 동작을 대조한다. 코드가 실행된다는 사실은 설계 충족의 증거가 아니다.
2. **합의된 원칙**과 코드가 다르면 원칙을 구현 목표로 삼는다. 현재 코드를 그대로 사용해야 한다고 해석하거나, 코드 동작에 맞춰 RQ·target·평가 규칙을 조용히 바꾸지 않는다. 수정 범위·저장 포맷·구현 기법은 담당자가 실제 자료와 코드에 맞춰 정한다.
3. **열린 선택**은 표의 예시나 현재 코드 방식으로 자동 확정하지 않는다. 실제 데이터의 품질·schema 때문에 원칙이 성립하지 않는다면 **발견한 사실, 영향받는 RQ, 가능한 대안과 비교 기준**을 기록해 팀에 공유한다. Threshold·affine/DTW 방식·feature·모델 선택은 pilot 결과로 결정하고, 합의된 연구 방향의 변경은 프로젝트 리더와 결정한다. 이 문서는 agent에게 파일 수정이나 push를 독립적으로 허가하지 않는다.

| 구분                      | 예시                                                                                                                     | 담당자가 할 판단                                                          |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------- |
| **유지할 연구 원칙**      | 원본 시간축·DTW 대응 추적, 검증된 game 단위 grouping, RQ3의 13-zone 주 target, held-out game 보호, pre-release 정보 경계 | 구현이 충족하는지 검증하고, 충돌하면 차이를 해결하거나 변경 필요성을 공유 |
| **데이터 후 결정할 선택** | Affine 채택·적합 단위, DTW reference, feature/QC cutoff, RQ2의 실행 가능한 검정 통계량, RQ3 cutoff·모델 규모·주 지표     | 후보를 같은 자료·분할에서 비교하고 효과·품질·coverage를 근거로 선택       |
| **담당자 재량의 구현**    | NPZ 외 저장 포맷, 모듈 구조, 계산 최적화, 시각화 형식                                                                    | 산출물 계약과 재현성만 만족하면 자료와 도구에 맞춰 결정                   |

| 기존 코드·README에서 보이는 동작                            | 이 연구에서 따라야 할 설계                                             | Agent가 확인할 일                                            |
| ----------------------------------------------------------- | ---------------------------------------------------------------------- | ------------------------------------------------------------ |
| 여러 단계가 투수별 `date`로 game을 묶음                     | 검증된 `game_pk`를 game grouping의 기본값으로 사용                     | 전달본의 ID를 검증하고 선별·affine·RQ1·RQ3의 grouping을 점검 |
| 원시 NPZ는 17관절이나 `pose_30fps.npz`는 처리된 12관절 중심 | 원본 17관절·원래 timestamp와 정제/DTW 대응을 다시 추적 가능하게 보존   | 원본 접근성과 `A_uncal`·mask·path의 연결 및 복원 시험        |
| `s5_dtw.py`가 전체 `frame_keep`로 path 계산                 | RQ3 pre-release 입력은 지정 cutoff까지의 정보로 별도 계산              | Full path 앞부분을 잘라 재사용하지 않고 prefix variant 검증  |
| 코드의 `BR*`는 오른손목 속도 peak                           | 실제 ball release와 구분하고 추출본 `release_event_*`와 정의·오차 비교 | Event 출처·미래 frame 의존성·manual review 상태 기록         |
| `A`를 생성해도 선택 방식이 `none`일 수 있음                 | Affine 효과를 pilot으로 판단하고 `A_uncal`과 비교                      | `none` 결과를 camera 보정 성공으로 보고하지 않음             |

위 표는 **이미 수정됐다는 체크표가 아니다.** 코드와 실제 전달본을 다시 확인한 후 합의된 원칙과의 차이를 해결한다. Affine처럼 **방법 자체가 열린 항목은** 표의 현재 코드 방식이나 예시를 강제하지 않고 pilot 비교로 선택한다. 적용 불가 사유와 결정 근거는 [결정 기록](#설계-결정-기록-양식)에 남긴다.

## 0. 이 문서의 상태와 읽는 방법

### 먼저 알아야 할 것

- **연구 목표:** 같은 투수의 포심(FF) 반복 투구에서 중계 영상으로 관측한 2D pose의 motion consistency(RQ1)를 측정하고, 그 차이와 최종 pitch zone의 관계(RQ2), pre-release 동작의 위치 예측 정보(RQ3)를 단계적으로 확인한다. 한 투수·한 구종부터 시작해 투수와 구종 차이가 첫 분석에 섞이는 것을 줄이고, 다른 투수로의 일반화는 후속 연구에서 확인한다. 현재 우선 대상은 Gerrit Cole의 포심 약 3,000개를 목표로 한 자료이며 유효 표본 수는 미확인이다.
- **협업 방식:** 프로젝트 리더가 연구 질문과 큰 설계 선택을 결정해 팀에 공유한다. 담당자는 자신의 AI agent와 실제 자료·코드를 보며 구현 세부사항을 정할 수 있다. 현재 문서에 열린 선택은 임의의 고정 명세가 아니다. 선택 전 비교 기준을 쓰고, 채택 근거·대안·결과·한계를 결정 기록에 남겨 관련 문서를 갱신한다.
- **자료 상태:** 팀이 보고한 새 추출본의 풍부한 metadata 필드 목록은 받았지만 해당 코호트 파일은 확인하지 못했다. 현재 `data/`에는 추출 예시 100개와 기존 Cole 전처리 완료본이 있다. `sample/`과 이 두 자료를 새 약 3,000개 완료본이나 해당 코호트의 zone label 검증 증거로 취급하지 않는다.
- **연구의 현재 위치:** Stage 0·1과 RQ1·RQ2의 설계 방향, RQ3의 주 target·회고적 pre-release 설정·static–temporal 비교 틀이 정리됐다. 해당 구현과 실제 결과가 완료됐다는 뜻은 아니다. RQ3의 정확한 cutoff, 유효 class/game 수, 최종 모델 규모와 주 평가 지표는 실제 데이터를 본 뒤 결정한다.

| 정보의 종류                        | 이 문서에서의 의미                      | 충돌이 보이면                                                       |
| ---------------------------------- | --------------------------------------- | ------------------------------------------------------------------- |
| **합의한 설계**                    | 팀이 채택한 분석 방향과 결정 절차       | 구현 결과와 다르면 근거를 확인하고 리더에게 변경 이유를 공유        |
| **현재 checkout에서 확인한 코드**  | 지금 파일을 실행하면 따르는 처리 방식   | 설계와 다를 수 있으므로 코드가 설계를 이미 만족한다고 추정하지 않음 |
| **팀이 보고한 실제 추출본 schema** | 전달될 데이터에 있다고 알려진 필드 이름 | 파일을 받으면 값·누락률·join 관계를 직접 검증                       |
| **열린 결정**                      | pilot이나 RQ 결과를 보고 선택할 문제    | 후보·판단 기준·결정권자를 기록하고 확정 결과를 문서에 반영          |

이 checkout의 Git remote는 `https://github.com/jhkim23/timeseries-team1.git`으로 확인했다. 문서는 `docs/`, 추출/전처리 자료는 `data/`, 코드와 코드별 안내는 `preprocess/`·`analysis/`에 있다. 작업을 시작할 때 Git 상태와 실제 데이터 위치를 다시 확인한다. 이 handoff는 작업 맥락이며, 파일 변경·Git push 권한을 자동으로 부여하지 않는다. 한국어 문서의 UTF-8 인코딩을 확인하고 영어 학술 용어를 억지로 번역하지 않는다.

**사용자가 전달한 작업 규칙:** 직접적인 파일 수정 요청이 없으면 문서를 포함해 파일을 임의로 바꾸지 않는다. Git/GitHub 작업에서는 사용자의 명령 없이 파일을 수정·삭제하거나 push하지 않는다. PDF·Word·Excel·PowerPoint처럼 일반 텍스트로 정확히 읽기 어려운 문서는 우선 설치된 MarkItDown으로 별도 Markdown을 추출하고, 표·수식·그림의 누락을 점검한다. 설명 문서는 자연스러운 한국어로 쓰되 academic term은 필요한 경우 영어를 유지한다. 프로젝트 리더와 논의 중인 큰 설계 선택을 agent가 독단적으로 확정하지 않는다.

- **합의한 방향:** 같은 투수·포심의 반복 투구를 대상으로, 원본과 정렬 결과를 함께 보존하고, 정규화된 keypoint와 2D geometry를 폭넓게 계산한 뒤 품질·통계·예측 실험으로 선별한다. RQ1의 game 간 주 분석은 game 단위 affine 보정 후보 `A`를 우선 검토하고 보정 전 `A_uncal`을 민감도 분석에 남긴다. 실제 선택 방법이 `none`이면 camera 보정 결과라고 해석하지 않는다. DTW mapping에서 실제 timing feature를 추출한다.
- **코드에서 확인한 현재 상태:** 아래 `preprocess/` 및 `analysis/` 설명. 코드는 설계 방향 전체를 아직 구현하지 않았다.
- **후보·미확정 사항:** 표에 나온 새 feature, 데이터 품질 cutoff, RQ2의 실제 분석 가능 범위와 구체적인 검정 통계량, RQ3의 cutoff·모델 크기·주 평가 지표. 데이터 pilot 이후 팀이 이 문서의 비교 절차를 따라 결정하고 근거를 기록한다.
- **이전 문서와의 관계:** `baseball_pose_research_plan_updated.md`와 `TS_related_work_analysis_and_research_scope_consolidation.md`는 연구 배경을 제공한다. 서로 다른 시기의 계획을 포함하므로 현재 작업 순서와 정규화·DTW·표본 현황은 본 문서와 `project_design.md`를 따른다.

이 프로젝트의 주장은 관측된 **2D broadcast pose**에 한정한다. Keypoint 기반 proxy를 실제 ball release parameter, 3D 어깨 외회전, 3D pelvis/trunk rotation, 인과적 제구 메커니즘으로 명명하지 않는다. 최종 location은 의도한 목표 위치와 다를 수 있다.

## 1. 연구 목적과 작업 순서

동일 투수의 같은 구종을 비교한다. 현재 우선 대상으로 논의한 자료는 Gerrit Cole의 포심(FF) 약 3,000개이며, 이 수량은 **실제 유효 표본 확인 전의 목표치**다. 여러 game의 중계 화면을 통합하므로 카메라 시점과 영상 품질은 주요 교란 요인이다.

1. **Stage 0 — 원본과 정규화·DTW 계보 보존:** 원본 17-keypoint `(x,y,confidence)`, 원래 timestamp·frame index, 정제/정규화 좌표, 품질 mask, 이벤트, affine transform, DTW 기준과 path를 `video_id`로 연결한다. 정렬 전 시계열을 재구성할 수 있어야 한다. 전처리 담당자가 코드를 수정할 후속 작업이다.
2. **Stage 1 — 공통 feature bank 구축:** 계산 가능한 후보를 하나의 registry에 등록·계산한다. framewise 시계열과 투구별 summary, 필요하면 예측 cutoff별 variant를 함께 관리한다. 같은 feature의 정의·좌표계·mask가 RQ마다 달라지는 것을 막기 위해 후보와 품질 기록을 공유한다. RQ1/2/3은 이 bank에서 각자 사용할 후보를 선택하며, RQ3용 별도 feature engineering 체계를 만들지 않는다. 품질 점검 전에는 모든 후보를 모델에 일괄 투입하지 않는다.
3. **Stage 2 — RQ1 motion consistency:** feature별 정렬된 시점의 투구 간 분산, 구간별 변동성, 실제 timing, game 안/간 차이, 관절 간 협응을 탐색한다.
4. **Stage 3 — RQ2 motion–location association:** 관찰된 동작과 13-zone 범주의 연관성을 game·다중비교·라벨 불균형을 고려해 평가한다. 안쪽 9개 zone에만 대표 중앙점 좌표를 부여하고 바깥쪽 4개는 방향·outside로 표현한다. 실제 투구 좌표가 없는 현재 설계에서는 zone 수준의 관계만 주장한다.
5. **Stage 4 — RQ3 classifier modeling:** 관측된 13-zone을 주 target, zone 안/밖을 보조 target으로 하는 회고적 pre-release 분석이다. 동일한 cutoff·투구·game split에서 static, 순서 없는 여러 frame 요약, temporal summary, ordered sequence를 비교한다. Context 대비 pose와 static 대비 temporal의 추가 예측력을 확인하고, online 예측은 별도 후속 확장으로 둔다.

RQ1은 location label이 없어도 진행할 수 있다. RQ2의 zone 표현과 기본 검정 방향은 합의했으나 실제 분포·결측·game별 비교 가능성을 확인해야 주 분석 통계량을 확정할 수 있다. RQ3의 모델군과 입력 비교 틀은 정했지만 정확한 cutoff·모델 구조·평가 지표의 최종 선택은 데이터 audit 뒤에 남아 있다. 처음에는 한 투수의 FF를 다루며, 다른 투수 자료가 생기면 투수 간 동작 차이와 모델 일반화를 별도 확장으로 다룬다.

### Game grouping 기본값과 예외 처리

팀이 전달한 실제 추출본의 필드 목록에 **`game_pk`**가 있다. 이를 검증해 `game_group_id`의 기본값으로 사용한다. `pitch_uid`가 투구 단위, `video_asset_id`/`video_id`가 영상 단위인지 확인하고, 한 투구에 여러 영상이 연결되어도 독립 투구로 중복 계산하거나 서로 다른 평가 fold에 나누지 않는다. `pitch_uid`, `play_id`, `game_pk`, `at_bat_number`, `pitch_number`의 cardinality·충돌을 점검한다. `game_pk`가 없거나 불일치할 때만 `pitcher_mlbam_id + game_date`를 잠정 proxy로 검토하며, `identity_method`·`identity_evidence_json`·`group_key_source`와 대조한다. 날짜만으로 다른 경기를 구별할 수 없는 기록은 review 대상으로 표시한다. `group_source=game_pk|date_proxy|unresolved`, 누락·중복·충돌·제외 이유를 manifest에 남긴다.

RQ1의 game 안/간 분해와 RQ3의 group split에는 동일한 검증된 `game_group_id`를 사용한다. 같은 game의 투구는 촬영·경기 조건을 공유하므로 pitch 단위 random split은 새 game에 대한 일반화를 과대평가할 수 있다. 같은 game 안에서 broadcast view가 바뀌어도 train/test에 나뉘지 않게 group은 유지한다. 그러나 affine 적합 단위가 반드시 game 전체일 필요는 없다. `camera_view`, `camera_view_source`, `camera_view_review_required`를 보고 view가 섞여 단일 transform이 부적절하면 view별 보정 가능성을 점검하거나 해당 부분에 affine을 적용하지 않는다. 이 예외와 영향을 받는 투구 수를 기록한다.

### Stage 0 산출물 계약과 acceptance check

특정 저장 확장자는 고정하지 않는다. 대신 각 `video_id`에서 (1) 원본 full-FPS 17-keypoint `(x,y,confidence)`와 timestamp/frame index, (2) 정제 행에 기여한 원본 frame/time과 resampling·보간 방식 및 valid/interpolated mask, (3) 정규화 원점·고정 scale·투구별 `A_uncal`/`A`와 적용 transform, (4) 이벤트의 원래 시간과 confidence/QC, (5) DTW 기준 투구·정렬 구간·path의 index 의미·aligned 좌표·품질 flag를 추적할 수 있어야 한다. 현재 사용하는 12관절만 보존하면 제외된 관절과 원래 frame에서 품질을 재검토하거나 새 feature를 재계산할 수 없으므로 원본 17관절의 접근성을 유지한다. Raw를 산출물에 복제하지 않는다면 원본의 지속적으로 접근 가능한 위치, 무결성 확인값, 입력 버전을 남겨 같은 시계열을 다시 읽을 수 있어야 한다.

수용 시험에서는 여러 game/view와 good/bad QC 사례를 골라 다음을 실제로 재구성한다. 원본 frame/time에서 정제 행을 찾고, 저장된 원점·scale·transform으로 `A_uncal`과 `A`를 재계산한다. 원래 좌표와 path로 `A_warped`와 `tau[k]=timestamps_sec[path[k]]`를 다시 만들고 저장 결과와 비교한다. 각 `video_id`의 원본–처리 결과 연결과 `pitch_uid`–영상 자산의 일대다 가능성, timestamp 단조성, path index 범위와 비감소성, 양끝 잘림, mask·제외 사유의 전달도 확인한다. 저장 정밀도에 따른 허용 오차와 표본 수를 pilot 전에 문서화하고, 실패 사례·수정 여부를 acceptance log로 남긴다. 이 시험을 통과해야 RQ1/2/3에 동일한 자료 계보를 제공할 수 있다.

## 2. 현재 checkout에서 확인한 데이터·코드 상태

### 파일과 실제 사용 가능 자료

- 연구 문서는 `docs/`, 입력과 전처리 산출물은 `data/`, 전처리 코드는 `preprocess/`, 분석 코드와 분석 결과는 `analysis/`에 둔다.
- 현재 checkout의 `data/extracted/picklebot_pose_dataset_compact/`에는 `clip_manifest.csv`와 투구별 NPZ 100개가 있고, `data/preprocessed/GerritCole_30fps_v1/`의 README에는 기존 Cole 투구 5,036개의 전처리 자료라고 적혀 있다. 두 자료는 서로 같은 입력이 아니며, 새 약 3,000개 포심 코호트로 검증된 것도 아니다. `sample/` 역시 새 코호트를 대신하지 않는다. 새 전달본의 manifest·경로·표본 수·label 연결을 확인하기 전에는 해당 연구 결과 수치나 구현 성공을 주장하지 않는다.
- 현재 설정 `preprocess/analysis_config.json`의 `main_FF_2022_23`은 FF·2022/2023·high FPS 세트다. 이것이 새로 전달받을 약 3,000개 코호트와 동일하다고 가정하지 않는다.
- 현 코드와 README 기준 원시 투구 NPZ는 COCO 17관절의 `keypoints_xy`, `keypoint_scores`, `timestamps_sec`, `frame_indices` 등을 포함한다. 전처리 중 12개 관절(좌·우 shoulder/elbow/wrist/hip/knee/ankle)을 사용한다.

### 팀이 전달한 실제 추출본의 필드 목록: 아직 파일 값은 미검증

아래는 팀원이 보고한 **실제 추출본의 schema 정보**다. 현재 checkout에서 파일을 직접 읽어 확인한 결과가 아니다. 컬럼 존재, null 비율, 값의 의미, 여러 테이블 사이의 cardinality와 join 성공률은 전달받은 뒤 audit한다. 특히 `context_enrichment_json` 속에 추가 값이 있을 수 있지만 확인 전에는 `plate_x`·`plate_z`가 있다고 가정하지 않는다. 사용자가 파악한 현재 자료에는 실제 투구 좌표가 없으며 RQ2는 zone label을 기본으로 설계한다.

| 범위               | 보고된 주요 필드                                                                                                                                                                                                                                                   | 먼저 확인할 것                                                     |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------ |
| 투구·경기 identity | `pitch_uid`, `play_id`, `game_pk`, `at_bat_number`, `pitch_number`, `game_date`, `season`                                                                                                                                                                          | 투구/경기 중복·충돌, `game_pk` coverage                            |
| 투수·구종·상황     | `pitcher_mlbam_id`, `batter_mlbam_id`, `p_throws`, `stand`, `pitch_type_normalized`, `balls`, `strikes`, `inning`, 주자·점수 필드                                                                                                                                  | 동일 투수 FF 코호트, RQ2 context 분포                              |
| 위치·결과          | `zone_source_raw`, `pitch_result_source`, `field_status`                                                                                                                                                                                                           | raw zone 번호 체계, 결측·출처, 판정 결과와 zone의 구분             |
| join·provenance    | `identity_method`, `identity_evidence_json`, `context_enrichment_json`, `source_dataset`, `source_version`, `retrieved_at_utc`                                                                                                                                     | label join 근거와 version, 불확실한 사례                           |
| 영상·camera        | `video_asset_id`, `video_id`, `video_link`, `camera_view`, `camera_view_source`, `group_key`, `group_key_source`                                                                                                                                                   | 한 투구의 복수 영상, view 신뢰도와 game 내부 변경                  |
| 이벤트·시간축·QC   | `release_event_frame`, `release_event_timestamp_sec`, `release_event_manual_review_status`, `keypoint_file`, `timestamp_source`, `time_base_num/den`, `fps`, `pose_quality_status`, `pose_qc_status`, `throwing_arm_usable_valid_ratio`, `tracking_id_switch_risk` | release proxy의 신뢰성, 원본 timestamp 접근 가능성, exclusion 사유 |

추출 실행 관련 `run_id`, `extraction_fingerprint`, model revision과 segment/shot 선택 기록도 보고되었다. 이를 이용해 품질 문제가 특정 실행·구도·segment에서만 발생하는지 추적한다. **Metadata의 timestamp·frame count 필드만으로 원본 keypoint 시계열이나 DTW path가 보존되었다고 결론 내리지 않는다.** `keypoint_file` 내용과 Stage 0 산출물을 별도로 확인한다.

### 현재 전처리 흐름

| 단계      | 코드·확인된 기능                                                                                                                    | 설계상 후속 확인                                                                                     |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| 선별·정제 | `selection.py`, `s2_clean.py`: 품질 선별, 결측 처리, 평활화, 약 30fps 정제 좌표와 mask                                              | 원본 full-FPS 17관절을 완료본에서 별도로 보존·연결할 필요가 있음                                     |
| 이벤트    | `s3_events.py`: onset, PKH, FS, BR* 추정                                                                                            | BR*는 PKH 후 오른손목 속도 peak에 기반한 proxy. 이벤트 검출의 미래 frame 사용 여부와 오차 평가 필요  |
| 정규화    | `s4_normalize.py`: PKH 골반 중심 고정 원점, 준비 자세 몸통 길이의 투구별 고정 scale. `A_uncal`에 game 단위 affine을 적용한 `A` 생성 | affine 선택 방식과 transform이 실제 동작 차이까지 제거하는지 pilot 검증 필요                         |
| 압축      | `pose_io.py`: `pose_30fps.npz`에 `A`, mask, 처리된 timestamp·frame index 등 저장                                                    | 투구별 `norm/*.npz`의 `A_uncal`은 현재 압축본에 포함되지 않음. 원본 17관절도 포함되지 않음           |
| DTW       | `s5_dtw.py`: 기준 투구의 각 frame을 대상 투구의 원래 frame index로 대응시키는 path, `A_warped`, 자른 구간, QC 저장                  | 현재 `frame_keep` 전체를 정렬하며 BR* 이후가 포함될 수 있음. RQ3 pre-release용 path는 별도 설계 필요 |

**새 agent가 놓치기 쉬운 설계–구현 차이:**

| 주제             | 이 checkout의 현재 코드/확인 상태                                                                                                                                             | 현재 설계가 요구하는 후속 작업                                                                                                                |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| Game grouping    | `selection.py`, `s4_normalize.py` 등은 `date`로 묶는다. `preprocess/README.md`도 이를 현재 동작으로 설명한다.                                                                 | 전달본의 `game_pk`를 검증해 분석·평가 grouping의 기본값으로 사용한다. 선별·scale fallback·affine 적합에 날짜가 남아 있는 곳도 확인한다.       |
| 투구와 영상 단위 | `input_data.py`의 기본 manifest key와 merge는 `video_id` 중심이다.                                                                                                            | `pitch_uid`와 `video_asset_id`의 실제 cardinality를 확인해 같은 투구의 복수 영상이 통계 표본이나 평가 fold를 늘리지 않게 한다.                |
| Release event    | 현재 `s3_events.py`의 `BR*`는 오른손목 속도 peak proxy다. 팀 보고 schema에는 별도의 `release_event_frame`, `release_event_timestamp_sec`, manual review/evidence 필드가 있다. | 두 이벤트의 정의·시간 원점·오차·review 상태를 대조한다. 이름만 보고 동일하거나 실제 ball release라고 가정하지 않는다.                         |
| 원본 보존        | 원시 NPZ에는 17관절과 timestamp가 있으나 현 `pose_30fps.npz`는 처리된 12관절 중심이다.                                                                                        | 전달본의 `keypoint_file` 접근성과 원본·정제본·정규화본·DTW path의 왕복 연결을 검증한다. Metadata 요약 필드만으로 원본 보존을 인정하지 않는다. |
| RQ1–RQ3 분석     | `analysis/`는 일부 2D angle·DTW 그림의 탐색 코드다.                                                                                                                           | 공통 feature bank, RQ1 통계, RQ2 검정, RQ3 학습·평가를 후속 구현한다. 기존 탐색 코드의 결과를 연구 질문의 완료 결과로 취급하지 않는다.        |

공개 Picklebot-130K의 영상 규격이나 현재 코드의 약 30fps 정제 규칙을 **전달될 실제 추출본의 FPS·해상도와 동일하다고 가정하지 않는다.** 보고된 `fps`, `width`, `height`, `timestamp_source`, `time_base_num/den`, 원본/decoded frame count와 `segment_start_frame/end_frame`을 audit하고, 이벤트·timing feature의 해상도를 그 결과에 맞춰 해석한다.

현재 `s4_normalize.py`는 `S/M/SH/MH/none` 후보를 비교한다. `S/SH`는 stance를, `M/MH`는 stance·PKH·BR*를 보정 기준에 쓴다. 동일 game 안 투구를 반으로 나눠 후보를 평가한 뒤 선택한 방법을 전체 자료에 다시 맞춘다. 최종 선택 방식과 transform은 실제 산출물을 봐야 알 수 있다. Game 단위 보정을 먼저 검토하는 이유는 같은 game의 camera 조건을 공통으로 다루면서 투구별 자세 차이를 남기기 위해서다. 투구마다 transform을 맞추면 그 차이 자체가 제거될 수 있다. 동작 시점까지 보정의 기준으로 삼으면 RQ1에서 측정하려는 game 간 차이가 일부 제거될 수 있으므로, stance 중심 방식과 보정 전 결과를 함께 비교한다. 카메라의 3D 방향 차이는 단일 2D affine으로 완전히 복원되지 않는다.

**Affine pilot의 선택 절차:** 동일 투구·game 집합에서 `none`과 stance 기반 후보를 기본 비교하고, motion anchor를 쓰는 후보는 추가로 평가한다. 보정에 사용하지 않은 관절·frame의 game/view offset, 같은 game 안 투구별 분산과 궤적, 주요 angle·거리의 분포를 보정 전후로 비교한다. Skeleton overlay로 뒤집힘·비현실적인 체형 변화와 시간에 따른 왜곡을 확인하고, transform의 determinant·anisotropy·크기 및 실패 game 비율을 기록한다. 단순히 game 간 평균 차이나 anchor 잔차가 가장 작은 방법을 채택하지 않는다. 비보정 지점의 camera 차이를 줄이면서 동일 game 안 변동과 RQ1의 phase별 패턴을 보존할 때 채택한다. 지표가 충돌하거나 transform이 불안정하면 `none`/`A_uncal`을 주 분석으로 삼고 game/view별 층화 결과를 함께 제시한다. 사용한 후보·표본·그림·수치·선택/제외 이유를 결정 기록에 넣는다.

`s5_dtw.py`의 path는 **기준 frame index → 대상 투구의 전처리 배열 행 번호**다. 기준 투구는 네 이벤트 조건을 만족한 후보 중 `frame_keep` 길이가 가장 짧은 영상이며, 시작·끝 자유의 비대칭 subsequence DTW를 사용한다. 기준 길이는 자료에 따라 달라진다. `dtw_cost`와 이벤트 대응 오차는 정렬 품질 정보이며 실제 소요 시간이 아니다. `analysis/`에는 오른쪽 elbow·왼쪽 knee의 2D angle 품질을 점검하는 탐색 코드만 있고, 본 설계의 전체 feature 추출·RQ1/2/3 실험은 아직 구현되지 않았다.

**DTW pilot의 선택 절차:** 분석 코호트 안에서 keypoint·이벤트 품질, 길이, 동작의 대표성을 고려해 기준 투구 후보를 여러 개 정한다. RQ3 평가에 쓰는 기준·평균 궤적·정렬 hyperparameter는 매 training fold 안에서만 선택한다. 동일 투구 집합에 대해 기준 후보별 DTW, event alignment, 선형 시간 정규화를 비교한다. Path의 반복·건너뛰기, 과도한 시작/끝 절단, 원본 결측/보간 구간 통과, PKH/FS/BR* 대응 오차, 유효 투구 coverage를 점검한다. RQ1의 주요 분산 증가 지점과 timing 해석이 특정 기준/정렬법에만 의존하면 주장을 낮추거나 더 안정적인 정렬법을 주 분석으로 선택한다. Event duration은 원래 timestamp에서 계산하고 정렬과 독립적으로 보고한다. 기준·방법·QC 기준과 배제 투구 수, 대안별 RQ1 그림을 결정 기록에 연결한다.

## 3. 계산 규약: 해석 가능한 feature를 만들기 위한 공통 원칙

관절 약어: `LS/RS` = left/right shoulder, `LE/RE` = elbow, `LW/RW` = wrist, `LH/RH` = hip, `LK/RK` = knee, `LA/RA` = ankle. 오른손 투수의 throwing side는 오른쪽, lead side는 왼쪽이다. 좌투수로 확장할 때는 side 매핑을 명시적으로 바꿔야 하며, 현 파이프라인은 우투수만 지원한다.

투구 `i`, 원래 frame `t`에서 보정된 2D 좌표를 `p(i,t,j)`라 하자. 기본 연산은 아래와 같다.

```text
v(a,b)       = p(b) - p(a)                       # 상대 벡터
d(a,b)       = ||v(a,b)||₂                        # 2D 거리
theta(a,b,c) = angle(p(a)-p(b), p(c)-p(b))       # b를 꼭짓점으로 한 2D angle
area(u,v)    = |u_x v_y - u_y v_x|              # 2D 외적 크기
orient(u)    = atan2(u_y, u_x)                  # 영상 평면의 방향
```

- **좌표계:** game 간 RQ1 주 분석 feature는 `A`에서 계산하는 것을 우선 검토한다. 같은 계산을 `A_uncal`에도 적용해 보정 민감도를 점검한다. 먼저 `s4_method_choice.json`에서 선택된 방법을 확인한다. 방법이 `none`이면 `A=A_uncal`이므로 이를 camera 보정 결과라고 보고하지 않는다. angle·distance·area의 변화가 카메라 보정인지 실제 동작 제거인지 수치와 궤적 그림으로 검증한다. 보정된 angle도 실제 3D anatomical angle은 아니다.
- **Scale:** `A`와 `A_uncal`은 이미 투구별 고정 몸통 scale로 나눈 좌표다. Frame마다 scale을 다시 추정하면 자세 변화와 관절 추정 오차가 분모에 섞여 실제 시점별 변동을 왜곡할 수 있어 투구별 고정값을 기본으로 한다. 여기서 계산한 distance와 area는 각각 고정 몸통 길이와 그 제곱을 단위로 한다. Osawa의 *프레임별 오른쪽 몸통 길이*로 나눈 원 정의는 별도 variant로 계산한다. 두 정의를 같은 이름으로 저장하지 않는다.
- **결측:** 필요한 관절 중 하나라도 유효하지 않으면 해당 시점 feature는 결측 처리한다. 작은 벡터 길이로 angle 분모가 불안정하거나 hip 폭이 너무 작아 ratio가 발산하는 경우는 flag를 남긴다. 보간된 관절이 하나라도 들어간 feature는 `interpolated` flag를 전파한다. 결측을 0으로 대체하지 않는다.
- **시간:** framewise geometry는 원래 시간축에서 먼저 계산한 뒤 path로 재배열한다. 평균 skeleton에서 angle을 다시 계산하지 않는다. duration·속도·구간별 변화율은 정렬된 frame index가 아닌 원래 timestamp로 계산한다. 순간 acceleration/jerk는 약 30fps와 추정 잡음의 영향을 pilot에서 확인한 후에만 탐색한다.
- **prediction cutoff:** RQ3 주 실험의 pose·feature 값은 지정된 cutoff 이전 frame에서만 만든다. Retrospective 설정에서는 그 cutoff 경계를 **사후 영상으로 확인했다는 사실**을 별도로 표시한다. 실시간 예측과 같은 의미로 부르지 않는다. Full-sequence feature·DTW path를 앞에서 자르는 것으로 미래 정보 문제를 해결했다고 가정하지 말고, cutoff까지의 입력으로 필요한 정규화·이벤트·DTW·feature를 재계산한 variant를 공통 bank에 등록한다. Online 확장은 경계 판단 자체도 cutoff 이전 정보로 가능해야 한다.

## 4. Candidate registry: 계산할 feature의 범위

후보를 넓게 계산하되, 임의의 모든 관절 쌍·모든 구간·모든 통계량을 기계적으로 곱해 후보 수를 무한히 늘리지 않는다. 각 후보에는 해석 목적, 수식, 사용 관절, 출처/가설, 품질 검사와 사용 가능한 시점을 등록한다. 초기 상태는 `direct_2d_definition`, `2d_proxy`, `exploratory`, `qc_only`, `not_observable` 중 하나로 구분한다. **후보 등록은 채택이나 과학적 타당성의 증명이 아니다.**

### 4.1. Osawa et al. Table 1의 23개 명시 항목

논문 초록·본문에는 33개 feature라고 쓰여 있으나 Table 1에서 이름·정의를 직접 확인할 수 있는 항목은 아래 23개다. 나머지 10개를 추측해 재현하지 않는다. 이 연구의 성능은 투구 phase 분류에 관한 것이므로 pitch location 분석의 feature 유용성을 보증하지 않는다. 원 논문의 denominator는 매 frame의 `d(RS,RH)`이며, 표의 수식은 이를 따른다. 연구용으로 `A`에서 계산한 고정-scale 거리·면적 variant도 별도 후보로 둔다.

| ID  | 원 논문 feature         | 정의: 각 frame에서 계산                                                                                               |
| --- | ----------------------- | --------------------------------------------------------------------------------------------------------------------- |
| O01 | `norm_rt_forearm_dist`  | `d(RE,RW) / d(RS,RH)`                                                                                                 |
| O02 | `norm_rt_uparm_dist`    | `d(RS,RE) / d(RS,RH)`                                                                                                 |
| O03 | `norm_rt_hip_dist`      | `d(RS,RH) / d(RS,RH)`; 정의상 1이므로 정보량·원문 재현 여부 확인. 이름의 `hip`은 실제로 오른쪽 shoulder–hip 몸통 구간 |
| O04 | `norm_rt_knee_dist`     | `d(RH,RK) / d(RS,RH)`                                                                                                 |
| O05 | `norm_lt_hip_dist`      | `d(LS,LH) / d(RS,RH)`                                                                                                 |
| O06 | `norm_lt_knee_dist`     | `d(LH,LK) / d(RS,RH)`                                                                                                 |
| O07 | `rt_elbow_angle`        | `theta(RS,RE,RW)`                                                                                                     |
| O08 | `rt_shoulder_angle`     | `theta(RE,RS,RH)`                                                                                                     |
| O09 | `lt_elbow_angle`        | `theta(LS,LE,LW)`                                                                                                     |
| O10 | `lt_shoulder_angle`     | `theta(LE,LS,LH)`                                                                                                     |
| O11 | `rt_hip_angle`          | `theta(RS,RH,RK)`                                                                                                     |
| O12 | `rt_knee_angle`         | `theta(RH,RK,RA)`                                                                                                     |
| O13 | `lt_hip_angle`          | `theta(LS,LH,LK)`                                                                                                     |
| O14 | `lt_knee_angle`         | `theta(LH,LK,LA)`                                                                                                     |
| O15 | `shoulder_hip_ratio`    | `d(LS,RS) / d(LH,RH)`                                                                                                 |
| O16 | `norm_rt_elbow_size`    | `area(v(RS,RE), v(RE,RW)) / d(RS,RH)²`                                                                                |
| O17 | `norm_rt_shoulder_size` | `area(v(RS,RW), v(RS,RH)) / d(RS,RH)²`                                                                                |
| O18 | `norm_rt_trunk_size`    | `area(v(RS,LS), v(RS,RH)) / d(RS,RH)²`                                                                                |
| O19 | `norm_lt_trunk_size`    | `area(v(RS,LS), v(RS,LH)) / d(RS,RH)²`                                                                                |
| O20 | `norm_rt_hip_size`      | `area(v(RH,RK), v(RS,RH)) / d(RS,RH)²`                                                                                |
| O21 | `norm_rt_knee_size`     | `area(v(RK,RA), v(RH,RK)) / d(RS,RH)²`                                                                                |
| O22 | `norm_lt_hip_size`      | `area(v(LH,LK), v(RS,LH)) / d(RS,RH)²`                                                                                |
| O23 | `norm_lt_knee_size`     | `area(v(LK,LA), v(LH,LK)) / d(RS,RH)²`                                                                                |

`O03`은 원문 Table 1의 정의 그대로라면 상수라는 점이 중요한 구현 검증 항목이다. 상수 feature는 계산 결과와 이유를 기록하되 최종 모델 입력에서는 제외하는 게 자연스럽다. 다른 segment length도 실제 뼈 길이가 변하는 것은 아니므로 큰 변동이 추정 오류·투영·가림 때문인지 점검한다. 원문 cross-product의 부호/절댓값 표현은 문장과 그림을 다시 확인하고 signed variant가 필요하면 별도 이름으로 추가한다.

### 4.2. 이 프로젝트의 2D geometry 후보

| 후보 ID·그룹                  | 계산 방법                                                                              | 목적·출처·한계                                                                               |
| ----------------------------- | -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| G01 `keypoint_xy`             | 12개 관절의 `A[t,j,0:2]`, 총 24채널                                                    | 원 정보에 가까운 benchmark. 개별 좌표의 의미는 game affine과 원점 정의에 의존                |
| G02 `bone_vector`             | 양쪽 shoulder→elbow→wrist, shoulder→hip→knee→ankle, shoulder line, hip line의 `v(a,b)` | 상대 배치와 방향. 좌표와 중복되므로 모델 ablation 필요                                       |
| G03 `center_and_trunk`        | 어깨·골반 중심, `v(hip_center, shoulder_center)`                                       | 골반 이동과 projected trunk 변화. PKH 고정 원점이므로 골반 시계열 이동이 보존됨              |
| G04 `throwing_wrist_relative` | `v(RS,RW)`, `v(hip_center,RW)` 및 각각의 거리·수평/수직 성분                           | 손 궤적의 2D proxy. 공의 release point나 release angle은 아님                                |
| G05 `lead_foot_relative`      | `v(hip_center,LA)`, `v(RA,LA)` 및 성분·거리                                            | lead foot 위치와 2D stride proxy. 실제 지면상의 stride length와 다름                         |
| G06 `projected_orientation`   | trunk vector, shoulder line, hip line, shoulder→wrist의 `orient`                       | 영상 평면의 기울기·팔 방향. 3D trunk tilt/arm slot/hip–shoulder separation으로 명명하지 않음 |
| G07 `bilateral_asymmetry`     | 좌·우 대응 2D angle/거리의 차이 또는 상대 벡터                                         | 탐색 후보. 카메라 가림과 좌우 추정 비대칭에 민감                                             |
| G08 `signed_area`             | 선택된 관절 삼각형 외적의 부호 있는 값                                                 | 움직임 방향 구분이 필요한 경우 탐색. 카메라 좌우 반전·affine determinant 확인                |

G04는 ball release state가 location에 중요하다는 연구에서 **간접적** 가설을 얻지만 손목 좌표가 공의 상태를 측정한 것은 아니다. G05·G06은 pitching kinematics 연구에서 자주 쓰이는 3D 변수의 관측 가능한 2D proxy일 뿐이다. 이 관계를 직접 선행연구가 입증한 것으로 쓰지 않는다.

### 4.3. 변화량, timing, 관절 간 협응 후보

| 후보 ID·그룹             | 계산 방법                                                                                           | 사용 조건                                                                                       |
| ------------------------ | --------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| T01 `event_pose`         | onset/PKH/FS 및 이용 가능한 cutoff 근처에서 G/O feature 값                                          | 이벤트 검출 오차와 결측을 함께 기록. RQ3은 예측 시점 이전 이벤트만                              |
| T02 `event_delta`        | 같은 feature의 두 이벤트 값의 차이                                                                  | 움직임 방향과 크기; 절대 위치와 구분                                                            |
| T03 `phase_summary`      | 의미 있는 feature의 구간 평균·범위·구간 경향·경로 길이                                              | 무작위 조합을 피하고 추출 구간과 가설을 미리 기록                                               |
| T04 `event_duration`     | 원래 timestamp의 `t(event_b)-t(event_a)`                                                            | 전체 tempo와 onset→PKH, PKH→FS, FS→BR* 등. cutoff와 이벤트 품질 적용                            |
| T05 `phase_time_ratio`   | 한 구간 duration / 관측 가능한 전체 duration                                                        | 총 시간과 상대적인 구간 배분을 분리. 분모가 충분히 크고 관측 가능할 때만                        |
| T06 `time_map`           | 기준 index `k`에 대해 `timestamp[path[k]] - timestamp[시작점]`                                      | 정렬된 동일 동작 지점에 실제 도달한 시간. 기준 길이 채널 또는 사전 정의한 고정 bin 요약         |
| T07 `warp_profile`       | 총 duration을 따로 보존하고, `time_map`을 0–1로 정규화한 뒤 선형 진행률과의 차이·구간별 평균을 계산 | 이벤트 사이의 국소적인 빠름/느림. 기준 투구와 DTW 품질에 민감하므로 탐색 후보                   |
| T08 `joint_coordination` | 사전에 선택한 팔·하체 feature와 손목 궤적 사이의 시간 동조·공변화·lag 요약                          | Kusafuka et al.의 손 움직임 안정화 연구가 동기. 2D와 저 FPS에서 재현 가능성 확인                |
| Q01 `quality_covariates` | 유효 frame 비율, 보간 비율, apparent bone-length 변화, 이벤트 confidence, affine 변형 크기          | 우선 QC·민감도 분석용. 영상 품질 자체를 RQ3의 동작 신호로 오인하지 않음                         |
| Q02 `dtw_diagnostics`    | `dtw_cost`, 이벤트 대응 오차, 반복/건너뛴 step, 구간 양끝 접촉 여부                                 | 우선 정렬 QC. `dtw_cost`는 pose 차이와 기준 선택 영향을 섞으므로 timing feature로 명명하지 않음 |

`T06/T07`은 이 프로젝트의 계산 제안이며 논문에 직접 대응하는 baseball feature는 아니다. 기존 path만으로도 처리된 약 30fps timestamp와 연결한 pilot이 가능하지만, 원래 full-FPS 시계열을 보존하는 Stage 0 수정은 별도 수행해야 한다. 같은 총 duration을 가진 투구에서도 구간별 tempo가 다르면 profile은 달라질 수 있다. DTW path의 0-step/큰 jump에서 순간 기울기를 곧바로 물리적 속도로 해석하지 않고 구간 평균이나 누적 시간으로 요약한다.

### 4.4. 현 2D pose만으로 계산하지 않을 것

진짜 ball release position·projection angle·spin·velocity, 3D shoulder external rotation/MER, 3D pelvis/trunk rotation, hip–shoulder separation, 관절 토크와 지면 반력은 현재 12개 2D keypoint로 직접 측정할 수 없다. 별도 ball tracking, 3D calibration, 센서 또는 확실한 외부 데이터가 없으면 이 이름으로 feature를 만들지 않는다.

## 5. DTW mapping을 timing feature로 바꾸는 절차

### RQ1과 offline pilot

1. `s5_dtw_path.npz`의 `video_id`, `ref_id`, `path[k]`를 읽는다. `path[k]`는 대상 투구의 **원래 전처리 배열 행 번호**이므로, 먼저 `pose_30fps.npz`에서 같은 `video_id`의 `timestamps_sec`와 연결한다.
2. `tau[k] = timestamps_sec[path[k]]`를 만든다. 영상마다 시작 timestamp가 다를 수 있으므로 `tau[k]-tau[0]` 또는 관측 가능한 onset 기준 elapsed seconds로 바꾼다. 기준 선택을 registry에 기록한다.
3. 전체 `tau`를 하나의 채널로 정렬된 pose와 결합할 수 있다. 표 형태 모델에는 정해진 reference progress bin에서의 elapsed seconds, 사건 간 duration, 구간별 누적 시간, 총 duration을 투구당 행으로 요약한다. 총 duration을 나누어 제거했다면 반드시 총 duration을 별도로 보존한다.
4. RQ1에서는 `tau`의 시점별 분산과 이벤트 duration 분포를 pose의 시점별 분산과 나란히 본다. 큰 timing 분산을 정렬 실패와 구분하기 위해 event alignment·path jump·품질 mask를 대조한다.
5. T06/T07의 추가 가치가 있는지는 `pose only`, `pose + event duration`, `pose + event duration + warp profile`을 **같은 game 분할**에서 비교한다. time map의 bin 수와 요약 방식도 학습 자료 안에서 선택한다.

### RQ3 pre-release 경계

현재 path를 단순히 BR* 이전 지점에서 잘라도 pre-release feature가 되지 않는다. `s5_dtw.py`는 전체 `frame_keep`를 보고 최적 경로를 역추적하므로 뒤쪽 frame이 앞쪽 mapping에 영향을 줄 수 있다. 기준 투구도 전체 자료에서 선택한다. 예측 시점을 정한 뒤 **그 시점까지의 frame으로 path를 새로 계산하고 기준은 학습 game에서만 선택**한다. DTW만이 아니라 `s3_events.py`의 이벤트 검출도 일부 미래 frame에 의존할 수 있으므로, 연구가 목표로 하는 설정을 먼저 명시한다.

- **Retrospective pre-release pose analysis:** 전체 영상을 보고 이벤트 경계를 판정하되 모델의 pose 입력은 그 이전만 사용한다고 명시한다. 이는 실시간 선행 예측과 다르다.
- **Prospective/online prediction:** 예측 시점까지 관측된 frame만으로 이벤트·정규화·DTW·feature를 모두 계산할 수 있어야 한다. 지금 코드는 이 조건을 자동으로 만족하지 않는다.

**RQ3의 주 실험은 retrospective pre-release pose analysis**로 합의했다. 이는 영상 전체에서 경계를 확인할 수 있는 회고적 설정이고 온라인 예측 성능을 뜻하지 않는다. Online은 주 결과가 성립하고 입력 계산의 미래 정보 의존성을 제거할 수 있을 때 별도로 확장한다. `S/M/SH/MH` affine 보정의 기준에 BR*가 들어간 경우에도 해당 cutoff에 어떤 정보가 사용됐는지 기록한다. Test game의 pose로 test game affine을 다시 맞추는 방식은 transductive 절차가 될 수 있으므로 평가 프로토콜에 명시하고 training-only/보정 전 baseline과 구분한다.

**Cutoff 결정 절차:** RQ1의 변동 구간과 RQ2의 zone 관련 구간을 참고해 사전 후보를 만들되, RQ2를 평가용 game 전체에서 탐색한 결과로 RQ3의 cutoff를 확정하지 않는다. 후보마다 실제 timestamp 기준 관측 구간, 이벤트 경계의 신뢰도, 유효 game/투구 수와 feature coverage를 표로 만든다. 같은 cutoff에서 static·temporal 비교의 입력 가능 범위와 평가 투구를 맞춘다. Model selection과 cutoff 선택은 training game 내부에서만 수행하고, held-out game의 label·성능을 반복해서 보며 고르지 않는다. `full retrospective`와 `prefix/online` variant를 공통 feature bank에서 분리하고 사용된 미래 정보를 명시한다. Online 확장에서는 원점/scale, affine, 이벤트, DTW, summary까지 모두 cutoff 이전 frame으로 계산 가능한지 데이터 계보로 검증한다. 성능을 높이려고 미래 frame을 조용히 허용하지 않는다.

## 6. RQ1에서 RQ2로 넘길 결과와 RQ2 분석 계약

**2026-11-09 후속 계획:** 보고된 RQ2에서는 일부 geometric summary의 zone·안/밖·방향성 연관성이 뚜렷하지 않고 PKH→FS timing에 작은 탐색적 신호가 남아 있다. 실제 결과 파일을 이 문서 작성 과정에서 대조한 상태는 아니다. [RQ2 마무리와 RQ3 연구 계획](RQ2_additional_research_plan.md)에 필수 품질·timing 점검, RQ3 진입 기준, 실제 시간축과 정렬된 입력의 대조 실험을 정리했다. 다음 담당자는 이 후속 계획과 아래 공통 계약을 함께 읽고, 이미 수행한 안/밖·방향성 검정을 새 필수 실험으로 반복하지 않는다. Threshold·모델 규모·구현 선택은 실제 자료와 pilot 근거로 정한다.

### RQ1 요약과 통계적 확인

RQ1은 `pitch_uid × aligned time × feature`의 평균·분산/SD·유효 표본 수를 그리고, 사전에 정한 phase의 분산 요약과 원래 timestamp 기반 timing을 별도로 보고한다. Game별 투구 수가 다르므로 **game별 요약을 같은 비중으로 평균한 결과가 주 결과**다. 투구 수 가중 결과는 *sensitivity analysis*로 재계산해 결론이 바뀌는지 확인한다. 미리 정한 phase 간 변동 차이는 game별 paired contrast와 game 단위 bootstrap confidence interval로 제시한다. 많은 frame별 유의성 검정으로 큰 구간을 사후 발굴하지 않는다. QC·camera·DTW·`A/A_uncal` 선택에 따른 패턴 변화를 함께 기록한다.

RQ2로 넘길 잠정 후보는 (1) 신뢰 가능한 feature·phase의 변동 결과와 선택 근거, (2) **투구별 signed deviation**: 대표 궤적 대비 어느 방향으로 벗어났는지, (3) 투구별 거리 또는 구간별 deviation 크기, (4) event duration과 time map/warp profile의 편차, (5) feature mask·pose/event/DTW QC 및 `game_pk`·camera·context다. 대표 궤적은 location label을 사용하지 않고 정의한다. RQ1에서 분산이 큰 구간은 우선 검토하되, 분산 크기만으로 RQ2 후보를 확정하지 않는다. 구현자는 결과·품질·새로 발견한 패턴에 따라 handoff 항목을 조정하고 결정 기록에 근거를 남긴다.

### Zone label 계약

현재 자료에서 투구별 실제 `plate_x`, `plate_z`는 **확보된 것으로 보지 않는다**. `zone_source_raw`의 실제 값과 join 근거를 검증하고 원본을 보존한다. Picklebot-130K 표준 label은 안쪽 `0~8`, 바깥쪽 `9~12`이며 원래 Savant `1~9, 11~14`에서 재번호화했다. 전달본의 `zone_source_raw`가 어느 체계인지 확인해 **이중 변환을 막는다**. Mapping 기준은 포수 시점, `x<0` 왼쪽, `y>0` 위쪽이다. [Picklebot 데이터 설명](https://huggingface.co/datasets/hbfreed/Picklebot-130K), [Baseball Savant zone 설명](https://baseballsavant.mlb.com/csv-docs)

**좌표를 추가한 이유:** `zone_id`는 범주이므로 번호 차이를 위치 거리로 쓰지 않는다. RQ2의 좌우·상하 방향성 분석에 필요한 공간 정보만 표현하려고 안쪽 3×3 구역에 명목상 중앙점을 부여한다. Strike zone 경계를 `[-1,+1]`로 둔 상대 좌표에서 세 등분한 각 칸의 중심이 `-2/3, 0, +2/3`이다. 실제 공의 통과 좌표나 물리적 길이가 확인된 것은 아니므로 13-zone 범주를 대체하는 연속 outcome으로 사용하지 않는다.

| `zone_id` | Savant 원래 zone | `x_center`, `y_center`               | 추가 정보                   |
| --------- | ---------------- | ------------------------------------ | --------------------------- |
| `0,1,2`   | `1,2,3`          | `(-2/3,+2/3), (0,+2/3), (+2/3,+2/3)` | `outside=0`                 |
| `3,4,5`   | `4,5,6`          | `(-2/3,0), (0,0), (+2/3,0)`          | `outside=0`                 |
| `6,7,8`   | `7,8,9`          | `(-2/3,-2/3), (0,-2/3), (+2/3,-2/3)` | `outside=0`                 |
| `9,10`    | `11,12`          | 정의하지 않음                        | 좌상·우상 방향, `outside=1` |
| `11,12`   | `13,14`          | 정의하지 않음                        | 좌하·우하 방향, `outside=1` |

안쪽 중앙점은 strike zone 중심 `(0,0)`과 좌우·상하 경계 `-1,+1`을 가정한 **명목상 대표 좌표**다. 바깥 zone은 유한한 물리적 경계가 정해져 있지 않아 중앙점을 만들지 않는다. 바깥쪽 `x_center/y_center`는 결측으로 두고 방향 변수와 `outside`만 기록한다. 이들 값을 `0`으로 채워 중앙 zone으로 오인하게 하지 않는다. `zone_id` 숫자 차이나 명목상 중앙점 거리를 실제 공 위치의 연속 거리 또는 위치 오차로 해석하지 않는다. `pitch_result_source`의 called strike/ball 판정은 `outside`와 별도 outcome이다. 라벨 유래 변수들은 RQ3의 **예측 대상·평가용**이며 pose 모델의 입력 feature로 넣지 않는다.

### RQ2의 질문, 주 검정, 보조 분석

실제 `plate_x/plate_z`가 없으므로 주 질문은 zone을 범주 그대로 사용한다. 같은 zone과 다른 zone의 동작 거리 비교는 임의의 zone 간 물리적 거리를 가정하지 않고 motion–location 관계를 직접 묻기 위한 선택이다. 명목상 중앙점은 아래의 방향성 보조 분석에만 사용한다.

1. **주 질문 후보 — 같은 zone에 간 투구의 동작은 더 비슷한가?** 동일 game 또는 비교 가능한 camera/context의 투구 쌍에서 미리 정한 motion distance를 계산하고 `Δ = mean(D_different zone) - mean(D_same zone)`을 보고한다. Feature·phase·거리 정의는 zone 결과를 본 뒤 고르지 않는다. Game별 효과를 계산할 수 있으면 같은 비중으로 요약하고, 투구 수 가중 결과를 sensitivity analysis로 확인한다. 같은 투구가 여러 쌍에 반복되므로 쌍별 독립 t-test를 쓰지 않는다. Game 안에서 **투구 단위 zone label**을 섞는 permutation test를 주 검정 후보로, game 단위 bootstrap을 효과크기 confidence interval 후보로 둔다. Permutation의 교환 가능성은 `stand`, count, game 내부 위치 전략을 보고 점검한다. Game 안 비교 가능한 zone이 부족하거나 game 수가 너무 적으면 검정 결과를 억지로 만들지 말고 사전 정의한 거친 outcome 또는 투구별 요약 분석으로 변경하고 이유를 기록한다.
2. **보조 질문 — 대표 동작과 가까운 투구의 zone이 더 모이는가?** 투구별 대표 궤적 이탈량을 기준으로 zone 분포의 집중도 또는 같은 zone 확률을 비교한다. 이탈량 구간을 나누는 기준, 각 game/구간의 투구 수 차이, zone 기본 빈도와 `stand`·count 차이를 함께 다룬다. 이것은 관측된 zone의 *분포 안정성*이지 목표 위치에 대한 제구 정확도가 아니다.
3. **보조 질문 — 편차의 방향이 위치 방향과 관련되는가?** 안쪽 9개 zone에서 signed motion deviation과 `x_center/y_center`의 관계를 각각 본다. 각 축은 사실상 세 단계의 범주이므로 결과는 좌우·상하 **zone 경향**으로 해석한다. 바깥 zone의 방향·`outside`는 별도 범주 분석에 쓰고 임의의 중앙점으로 합치지 않는다. 구체적인 회귀 또는 permutation 통계량은 표본 분포를 보고 정한다.

다수의 관절·phase·시점 결과는 **exploratory**로 표시하고 FDR 등으로 다중비교를 다룬다. 효과크기와 game별 변동, confidence interval, 유효 pitch/game 수를 p값과 함께 보고한다. `balls`, `strikes`, `stand`, camera/view와 game은 motion과 zone의 공통 원인이 될 수 있으므로 사전 가용성과 표본 크기를 확인해 층화·조정 또는 sensitivity analysis를 한다. 의도한 목표 위치가 없으므로 RQ2 결과를 causal control, command, accuracy로 명명하지 않는다. RQ2의 결과는 RQ3 feature 후보의 근거가 될 수 있지만 RQ3에서 held-out game 예측 기여를 따로 검증한다.

## 7. RQ3 classifier modeling 계약

### 질문과 target

RQ3의 주 질문은 **동일 투수 FF의 pre-release 2D pose가 새로운 game의 관측된 최종 13-zone을 예측하는 데 정보를 더하는가**이다. 13-zone을 유지해야 최종 위치의 세부 구분에 정보가 있는지 시험할 수 있다. 안/밖은 희소 class나 어려운 분류에서 예측 가능한 해상도를 살펴보는 보조 질문이며 주 target을 대체하지 않는다. 두 주 비교는 (1) 투구 전 context에 pose를 추가했을 때, (2) cutoff의 static 자세에 관측 구간의 temporal 정보와 순서 있는 궤적을 추가했을 때의 변화다. 높은 성능을 미리 전제하거나 모델 간 성능 차이를 인과적 biomechanical effect로 부르지 않는다.

- **주 target:** 검증된 `zone_id ∈ {0,…,12}`의 다중 분류. 라벨의 원래 번호 체계와 중복 영상·join 오류를 먼저 audit한다. 일부 class가 매우 드문 경우 주 target을 묵시적으로 변경하지 않고, 유효 class/game support와 평가 가능 범위를 보고한다.
- **보조 target:** 동일 label에서 파생한 `inside = 1(zone_id 0–8), 0(zone_id 9–12)`의 이진 분류. 이는 독립 label이 아니므로 13-zone 결과와 별개의 증거로 세지 않는다. `pitch_result_source`의 called strike/ball과 혼동하지 않는다.
- **입력 금지:** `zone_id`, `zone_source_raw`, `inside`, `x_center/y_center`, `pitch_result_source`, 투구 후 공의 속도·회전·궤적, 미래 count·score, `pitch_uid`·`video_id`·`game_pk` 같은 식별자 자체. ID와 game은 join·split·audit에만 쓴다. `camera_view`·venue·game_date처럼 촬영·경기 환경을 암기하게 할 수 있는 열은 주 pose 입력에서 제외하고 교란/분포 변화 분석에 사용한다. Context는 해당 투구 *전에* 알 수 있는 값만 후보로 둔다.

### 주 실험과 cutoff

주 실험은 **retrospective pre-release**다. 현재 이벤트 검출과 DTW가 전체 구간에 의존할 수 있어, 먼저 release 이전 pose에 zone 예측 정보가 있는지를 검증하고 online 가능성은 별도로 평가한다. Release 경계의 확인에 전체 영상이 사용될 수 있음을 공개하되, 각 cutoff의 모델 입력은 그 전 pose로 제한한다. 경계를 찾는 데 미래 영상이 쓰인 설정을 online이라고 부르지 않는다. `BR*`는 손목 속도 proxy이며, 실제 추출본의 `release_event_*`도 정의·manual review 상태를 검증하기 전에는 정확한 release로 가정하지 않는다. 해상도·frame 경계 오차 때문에 release 직전 한두 frame이 공의 움직임을 포함하는지 pilot에서 확인한다.

RQ1의 분산 증가 구간과 RQ2의 zone 연관 구간을 참고해 **사전 cutoff 후보**를 만들고, 후보별 frame coverage·표본·game·class support·event uncertainty를 기록한다. **RQ2의 label 기반 발견을 RQ3 후보에 활용하려면 RQ2 탐색 전에 RQ3 평가용 game을 먼저 떼어 놓고, training game 안의 RQ2 결과만 참고한다.** RQ2 전체 자료 결과를 이미 보고 cutoff/feature를 정했다면 그 held-out game은 RQ3의 독립 검증 자료가 아니다. 그 경우 독립적인 새 game을 확보하거나 RQ3를 탐색 결과로 표시한다. 예측용 cutoff·feature·모델의 최종 선택은 training game의 내부 group split에서 수행하고, 평가용 game은 최종 선택 뒤 한 번 평가한다. 컷오프가 바뀌면 feature의 `available_at`, 정렬 기준과 유효 표본도 달라질 수 있으므로 각 variant를 registry에서 구별한다. Cutoff별 성능 곡선은 가능하면 **공통으로 평가 가능한 투구**에서 비교하고, 포함 투구가 달라지면 탈락 이유와 zone 분포 차이를 함께 제시한다. **Full-sequence DTW path를 잘라 만든 prefix는 사용하지 않는다.** Online 확장은 event·정규화·affine·DTW·feature 계산을 모두 prefix만으로 재구현한 뒤 별도 평가한다.

### 공정한 static–temporal 입력 비교

한 cutoff에서 공통으로 사용 가능한 **동일 투구 집합과 game split**을 먼저 고정한다. 각 입력 수준의 feature 후보는 아래와 같다. 모든 후보를 무조건 투입하지 않고 §8의 QC와 내부 selection을 거친다.

| 입력 수준                            | 공통 bank에서 가져올 후보                                                                                                                                          | 비교가 답하는 질문                              |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------- |
| **S: static snapshot**               | cutoff 시점의 `A`/`A_uncal` 정규화 좌표, 주요 bone vector, 팔·몸통·하체 2D angle/distance, confidence/mask                                                         | 그 시점의 자세만으로 zone을 구별하는가?         |
| **U: unordered multi-frame summary** | cutoff까지 같은 frame 구간의 좌표·geometry 평균, range, SD, quantile 등. 시간 순서를 지운 요약                                                                     | 여러 장면을 본 것만으로 개선되는가?             |
| **T: temporal summary**              | 신뢰 가능한 event 간 자세 변화량, 구간별 이동/방향, 실제 timestamp 기반 duration·tempo, prefix time map/warp profile, RQ1 대표 궤적과의 signed/magnitude deviation | 변화의 방향과 실제 timing이 추가 정보를 주는가? |
| **Q: ordered sequence**              | cutoff 이전 `time × joint × coordinate` 또는 선별된 geometry 궤적; 실제 elapsed/Δt, 유효·보간 mask                                                                 | 순서를 보존한 동작 전체가 요약보다 더 유용한가? |

`U`의 SD는 여러 frame의 퍼짐을 나타내지만 순서가 없다. 따라서 `S → U`는 관측 frame 증가의 효과, `U → T/Q`는 동작 변화와 시간 순서의 추가 정보를 분리하는 데 도움이 된다. **`S` 대 큰 Transformer 하나의 성능 차이만으로 시계열 구조의 우위를 주장하지 않는다.** 가능한 곳에서는 같은 통계/표 형태 모델로 S·U·T를 비교하고, Q에는 작은 시계열 모델과 U/T 기반 모델을 함께 둔다. 모델 용량 차이가 남으면 결과 해석에서 명시한다. RQ1의 full-cohort 대표 궤적을 RQ3 feature로 그대로 사용하지 말고 해당 training fold에서 다시 추정한다.

### 모델군과 필요한 입력

| 모델군                                                                  | 입력 후보·학습 형태                                                                                                                                           | 채택 목적/조건                                                                                                        |
| ----------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------- |
| **Frequency prior**                                                     | 학습 game의 13-zone 빈도만으로 class 확률 예측                                                                                                                | 어떤 pose/context도 없는 기준. Class prior와 예측 확률을 학습 fold 안에서 추정                                        |
| **Regularized multinomial logistic regression**                         | 투구 전 `balls`, `strikes`, `outs_when_up`, `stand`, 주자·이닝·점수 등 검증된 context; S/U/T의 표 형태 pose summary를 별도 또는 결합해 한 투구 한 행으로 입력 | 주 통계 모델. Context-only, pose-only, context+pose와 S/U/T를 비교; scaling·regularization은 학습 내부에서 선택       |
| **Tabular tree ensemble**                                               | 동일한 검증된 context 및 S/U/T 요약                                                                                                                           | 단순 통계 모델이 놓치는 비선형 관계를 점검. 모델 종류·복잡도는 pilot 결과로 선택                                      |
| **Functional multinomial regression 또는 train-only 차원 축소 + logit** | 선별한 관절·angle 곡선의 basis/score와 필요한 context                                                                                                         | 곡선 형태의 해석 가능한 통계 모델이 필요하고 유효 표본이 충분할 때 선택적 도입                                        |
| **작은 시계열 신경망**                                                  | Q 궤적, elapsed/Δt 및 mask; 필요하면 별도 context branch                                                                                                      | 1D CNN/TCN 또는 GRU 등 한 계열부터 pilot. 입력 길이·결측 처리·규모를 학습 game에서 선택                               |
| **Transformer 계열**                                                    | Q의 같은 cutoff·투구·채널을 기본으로 하되 model-specific encoding을 기록                                                                                      | 표본과 작은 모델의 결과가 뒷받침할 때 확장. 성능 향상이 있더라도 위 입력 대조 없이 시간 순서의 효과라고 단정하지 않음 |

ARIMAX는 연속 시계열의 미래값 예측에 쓰는 모델이므로 현재 **투구별 13-zone 분류 모델군에서는 제외**한다. 다른 논문의 pose 기반 pitch type, 3D motion capture의 strike/ball, ball-tracking 기반 위치 예측 성능은 target·입력이 달라 직접 baseline 숫자로 사용하지 않는다. 필요하면 방법 선택의 배경으로만 인용한다. 반드시 모든 모델군을 실행해야 한다는 뜻은 아니다. **빈도/context 통계 기준, S·U·T 표 형태 비교, 적어도 한 Q 모델**을 우선 계획하고, Transformer·functional model은 실제 game/class 수와 단순 모델 결과를 보고 선택한다.

### Feature selection, tuning, 평가

1. **Eligibility:** cutoff 시점에 정의 가능한지, 원본 timestamp·mask·event·정규화 계보가 있는지, QC와 label join이 믿을 만한지 확인한다. 유효 pitch/game/class 수와 제외 이유를 먼저 고정한다. Label·result·game ID로부터 생기는 proxy leakage를 점검한다.
2. **표현별 후보 축소:** 좌표·geometry·event timing·DTW timing·signed deviation·context를 feature group으로 관리한다. 거의 상수인 변수, 높은 결측, 측정 오류가 잦은 후보는 근거를 남겨 제외한다. 상관이 높은 변수의 선택은 regularization이나 group별 ablation으로 처리하며, 큰 RQ1 분산이나 RQ2 *p*값만으로 채택하지 않는다.
3. **Training-only selection:** `game_group_id`를 유지한 inner validation에서 imputation, scaling, basis/FPCA, reference trajectory, feature selection, regularization, class weighting, cutoff와 hyperparameter를 선택한다. RQ1의 전체 자료 기술 결과와 RQ2의 training-game 결과를 구분한다. RQ2의 전체 자료 설명 결과를 보고 후보를 바꿨다면 기존 held-out game을 RQ3의 독립 검증으로 쓰지 않는다. 각 모델의 후보 수와 실제 선택 feature, 선택 빈도·game별 안정성을 기록한다. [Scikit-learn grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), [data leakage 안내](https://scikit-learn.org/stable/common_pitfalls.html)
4. **동일 조건 평가:** 최종 held-out game에서 S/U/T/Q와 context/pose 조합을 가능하면 동일 투구에 대해 비교한다. 후보 주 지표는 13-zone **macro-F1**이며, 실제 class support를 확인한 뒤 확정한다. Per-zone support·recall, confusion matrix, log loss, game별 성능·예측 확률을 함께 보고한다. 안/밖은 보조 분석이다. Rare class로 fold별 지표가 불안정하면 정의·해석 한계를 기록하고 주 target을 임의로 교체하지 않는다.
5. **추가 가치 판단:** `context + pose − context`, `U/T/Q − S`, `T/Q − U` 같은 **같은 투구의 paired 성능 차이**를 보고하고 game 단위 bootstrap confidence interval 또는 적절한 group-aware 절차로 불확실성을 제시한다. 13-zone class가 일부 game에 없을 수 있으므로 per-game macro-F1을 무조건 평균하지 않는다. Game별 support와 성능을 제시하고, 주 집계 방식은 class/game 분포를 확인해 분석 전에 정한다. Game 동일 비중과 pitch 수 가중 결과가 둘 다 정의 가능하면 차이를 sensitivity analysis로 본다. 여러 cutoff·관절·모델을 탐색한 최고 수치를 단일 검증 결과처럼 보고하지 않는다. 개선이 작거나 game마다 반대면 static 대비 temporal 우위를 주장하지 않고 null/불안정 결과를 보존한다.

### 실제 결과에 따른 확장 후보

- **예측 시점:** cutoff 성능 곡선에서 변화가 보이면 그 전후의 더 이른 시점과 prefix-only online 가능성을 확인한다. 이는 별도 구현·평가 계약이다.
- **위치 정보의 해상도:** 안/밖은 가능하지만 13-zone이 불안정하면 큰 구분과 세부 위치의 정보 차이를 분석한다. 안쪽 nominal center를 실제 공의 연속 좌표로 회귀시키거나 바깥 zone에 임의의 중앙점을 만들지 않는다.
- **RQ1·RQ2·RQ3의 연결:** game 안의 signed deviation·timing 차이가 RQ2와 RQ3에서 일관되게 기여하는지 확인한다. RQ2의 사후 발견을 RQ3 독립 검증처럼 재사용하지 않는다.
- **Camera·game 안정성:** `A`/`A_uncal`, camera view와 QC에 따른 성능 차이·확률 신뢰도를 확인한다. Game 차이를 모두 camera artifact나 투수의 실제 변동이라고 단정하지 않는다.
- **여러 투수:** 새 자료가 확보되면 pitcher별 motion variance·timing·zone 분포와 feature 기여가 어떻게 다른지 비교한다. `pitcher_mlbam_id`, handedness, pitcher별 reference/normalization·camera provenance를 보존한다. 한 투수의 결과를 다른 투수에게 일반화하지 않는다. 데이터가 충분할 때 **pitcher-specific model**, 여러 투수를 함께 학습한 **pooled model**, 새 투수를 완전히 남긴 **unseen-pitcher evaluation**을 별도 프로토콜로 비교한다. 같은 평가 투구·pitch type·가능하면 비슷한 학습량에서 모델을 비교하고, 표본·zone 불균형을 함께 보고한다. 새 투수의 일부 자료로 적응하는 설정은 zero-shot과 구별하고, 각 설정에서 그 투수의 평가 투구가 training/reference/normalization 적합에 들어가지 않게 한다. 같은 FF·공통 zone 정의와 group 분할을 먼저 확보한다. 좌완·우완 pose를 같은 방향으로 mirroring할 경우, pose 좌표계만 바꾼 것인지 zone label도 뒤집어야 하는지 관찰 시점과 label 좌표계의 정의로 판단한다. `zone_source_raw`와 원래 시점의 zone은 보존하고, 변환 규칙·적용 범위·역변환을 기록해 좌우 위치 의미가 모델마다 달라지지 않게 한다.
- **새 outcome:** 실제 `plate_x/plate_z`나 의도한 목표 위치가 나중에 확보되면 별도 연구 질문과 label 계보를 정의한다. 현재 명목상 zone center와 observed zone만으로 제구 정확도·의도 추정을 주장하지 않는다.

확장은 **현재 Stage 0–RQ3의 필수 완료 조건이 아니다.** 담당자는 각 후보에 대해 `연구 질문 → 착수 근거가 된 결과 → 필요한 새 데이터/품질 → 비교·분할 → 가능한 주장과 한계`를 짧게 기록하고 리더와 범위를 결정한다. 후보가 유의미해 보여도 원래 RQ의 평가용 game을 반복 사용해 후속 가설을 독립 검증처럼 보고하지 않는다.

## 8. Feature selection: 후보 계산과 과학적 주장 사이의 단계

### Registry에 필요한 필드

각 개별 feature 또는 묶음에 `feature_id`, `variant_id`, `version`, `formula`, `required_joints`, `coordinate_stream(A/A_uncal)`, `unit`, `raw/aligned time`, `event/cutoff dependency`, `available_at`, `alignment_scope(full/prefix/event/none)`, `fit_scope(training-only/per-game/transductive)`, `validity mask rule`, `interpolation rule`, `source DOI/URL`, `source relationship(direct/indirect/hypothesis)`, `RQ1/2/3 hypothesis`, `QC result`, `statistical result`, `model ablation result`, `RQ별 eligibility/decision`, `decision_reason`을 기록한다. `variant_id`로 full-sequence와 prefix 계산, affine 선택, DTW 기준/방식의 차이를 추적한다. 문헌의 3D 지표에서 가져온 2D proxy에는 원 지표와 측정상 차이를 별도 필드로 남긴다. 이 metadata는 **하나의 공통 bank 안에서 RQ별 사용 가능성을 판단**하기 위한 것이며 별도 RQ3 pipeline을 뜻하지 않는다.

### 선택 순서와 관찰할 지표

1. **Feasibility·QC:** 실제 코호트·game·라벨 수, feature coverage, 필요한 관절의 confidence/결측/보간, event availability, denominator의 안정성, angle jump, apparent bone length 변화, reference·affine에 대한 민감도를 확인한다. 결과가 불량하면 문헌에 있는 feature라도 채택하지 않는다. 사용할 수 있는 구간이 지나치게 짧은 투구는 이유를 기록한다.
2. **RQ1의 기술적 의미:** 정렬된 frame/구간마다 투구 간 평균·분산/SD와 유효 표본 수를 함께 제시한다. game 안 변동과 game 간 평균 차이를 분리하고, 보정 `A` 대 보정 전 `A_uncal`의 결과를 비교한다. 특정 지점의 급격한 분산 증가는 phase transition, 정렬 오차, missingness 변화, camera/view artifact를 점검한 후 해석한다. 단위가 다른 angle·거리·시간의 원분산을 하나로 평균내지 않는다. 손목 궤적이 안정적인데 관절별 분산이 큰 경우 관절 간 협응 후보를 본다.
3. **RQ2의 경험적 근거:** 위의 zone label 계약에 따라 13-zone 원본 범주를 주 outcome으로 다루고 안쪽 중앙점·바깥쪽 방향 표현을 보조 분석에 사용한다. 같은 투구가 여러 쌍에 반복되는 거리 분석에서 독립 표본 t-test를 사용하지 않는다. game 단위 bootstrap이나 투구 단위 permutation 등 의존성을 반영한 절차를 따른다. 관절×구간×시간대를 다수 비교하면 미리 정한 요약 구간/가설과 탐색 비교를 분리하고 FDR 등으로 다중검정을 다룬다. location과 관련돼도 목표 위치·구속·spin 등의 미관측 요인이 있으므로 인과관계를 주장하지 않는다.
4. **RQ3의 예측 기여:** §7의 target·S/U/T/Q 비교와 `game_group_id` 분할을 따른다. Imputation, scaling, feature selection, reference/평균 궤적, 모델 tuning은 **학습 fold 안**에서 수행한다. 같은 평가 투구에서 context 대비 pose, S 대비 U/T/Q, U 대비 T/Q의 차이와 game별 변동·confidence interval을 함께 본다. 큰 분산이나 작은 RQ2 *p*값만으로 RQ3 feature를 선택하지 않는다.

**선택 원칙:** 단일 *p*값이나 큰 분산만으로 채택하지 않는다. *p*값은 효과 크기 또는 중요성을 나타내지 않는다. Exploratory feature가 이번 자료에서 선택됐다면 별도 held-out game에서 재현성을 확인하고, 선택에 쓴 자료를 다시 독립 검증 자료처럼 보고하지 않는다. 후보가 결과 없이 탈락했더라도 값·QC·제외 이유를 남긴다. [ASA statement](https://www.amstat.org/asa/files/pdfs/p-valuestatement.pdf), [Benjamini–Hochberg FDR](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x), [Ambroise & McLachlan의 selection bias 연구](https://pmc.ncbi.nlm.nih.gov/articles/PMC124442/)

새 feature의 **근거**는 최소한 (a) 투구 동작이나 location과 연결되는 기전 가설 또는 관련 선행연구, (b) 실제 계산값의 측정 품질, (c) 연구 질문에 맞는 효과 크기·재현성 중 무엇을 확보했는지 구분해 기록한다. 선행연구가 없다는 이유로 탐색 후보에서 제거하지는 않지만, 발견 후 본 자료의 유의한 *p*값만으로 중요성을 입증했다고 주장하지 않는다. 선행연구의 ball release position/angle과 현재의 `RW` 위치/방향은 **간접 연결**이다.

## 9. RQ별 산출물 인터페이스

파일 포맷은 구현 담당자가 자료 크기와 도구를 보고 선택하되 다음 내용은 연결 가능해야 한다.

| 산출물                       | 최소 내용                                                                                                                                                                        | 사용처                                              |
| ---------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| per-pitch provenance         | `pitch_uid`, `video_asset_id`/`video_id`, `play_id`, `game_pk`, pitcher, pitch type, `game_group_id`와 `group_source`, input/output version, sample eligibility와 제외 이유      | 모든 RQ의 투구·영상 식별과 group split              |
| unaligned frame feature      | frame 순서, 원래 timestamp, `A`/필요한 `A_uncal`, feature 배열, feature별 valid/interpolated mask                                                                                | 실제 timing, feature QA, 재정렬                     |
| aligned frame feature        | 기준 `ref_id`, path, reference index, feature 배열·mask, 대응된 실제 timestamp                                                                                                   | RQ1 궤적·분산과 RQ2 동작 비교                       |
| per-pitch summary            | 이벤트·구간 요약, duration, warp summary, QC flag, feature version                                                                                                               | 통계 모델과 RQ3 표 형태 모델                        |
| label table                  | `pitch_uid`에 연결된 `zone_source_raw`/변환 `zone_id`, 번호 체계·출처, `outside`, 방향, 안쪽 zone의 nullable `x_center/y_center`, `pitch_result_source`, missingness와 join 근거 | RQ2·RQ3. 라벨 유래 값을 pose 입력열로 혼동하지 않음 |
| common feature registry/bank | 모든 후보·variant의 정의, `available_at`, 정렬·보정·적합 범위, mask, QC와 RQ별 사용 가능성                                                                                       | RQ1/2/3에서 후보 재사용                             |
| selection/decision ledger    | 모든 후보의 QC, RQ별 결과, 채택/보류/제외 이유와 설계 선택의 비교 근거                                                                                                           | 재현성·팀 handoff                                   |

RQ1의 주 분석은 개별 투구 전체를 단일 행으로 뭉개지 않고 `pitch × aligned time × feature` 구조를 사용한다. RQ3에는 표 형태 summary와 시계열 표현을 별도로 비교한다. 실제 data schema, 저장 포맷, 병렬화와 메모리 관리는 담당자의 pilot 결과에 따라 결정한다.

## 10. 팀원이 구현 전에 확인할 질문과 작업 순서

### 현재 열린 결정과 다음 설계 논의

| 결정 항목                  | 지금까지 정한 범위                                                                                                  | 확정할 때 필요한 근거                                                                              |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| 실제 코호트·label          | 같은 투수 FF 우선, `zone_source_raw` 보존, `game_pk` 우선                                                           | 고유 `pitch_uid`·game·zone 수, 결측과 복수 영상 관계, raw zone 번호 체계                           |
| 원본 계보·이벤트           | 17관절 원본과 timestamp/DTW path 보존, 기존 `BR*`는 proxy                                                           | 전달본 `keypoint_file` 내용, `release_event_*` 정의·manual review와 BR* 차이                       |
| game affine·DTW            | `A`/`A_uncal` 비교, reference·alignment 대안 pilot                                                                  | 보정 외 지점의 camera 차이와 game 안 동작 보존, path/event/QC 안정성                               |
| RQ1/2 세부 통계            | game 동일 비중 RQ1, 13-zone RQ2와 주 질문 후보                                                                      | feature/window의 품질, game 안 same/different zone 비교 가능성, context 분포                       |
| **RQ3: 실행 전 열린 선택** | 13-zone 주 target, 안/밖 보조 target, 회고적 pre-release 주 실험, S/U/T/Q 및 context 대비 pose 비교, `game_pk` 평가 | 정확한 cutoff·event 신뢰도, zone별 game support, 모델 규모·주 지표 확정, online 확장의 데이터 계보 |

RQ3의 목표·주 비교는 §7처럼 합의했지만 **최종 cutoff·feature 집합·모델 구조·성능 수치는 미확정**이다. `pitch_result_source`의 called strike/ball은 13-zone이나 기하학적 inside/outside와 다른 outcome이므로 별도 연구 질문 없이 섞지 않는다. 원천 `source_split`은 출처 정보로 보존하되 새로운 game 단위 평가를 대신한다고 가정하지 않는다. RQ1/2의 실제 결과는 가설·cutoff 후보를 좁히는 데 참고하되 RQ3의 held-out game label을 이용한 feature 선택은 금지한다.

**RQ2와 RQ3을 함께 진행할 때의 순서:** 데이터 audit에서 `pitch_uid`–`game_pk`–zone 연결과 game별 class support를 확인한 직후, RQ3에 쓸 held-out game을 먼저 정해 ID·분할 이유·label coverage를 기록하고 고정한다. 그다음 RQ1은 전체 코호트의 설명적 결과와 RQ3 학습 game에서 다시 계산한 후보 선정 결과를 구분한다. RQ2의 zone별 탐색은 RQ3 후보 선정에 이용할 계획이라면 학습 game 안에서 수행한다. RQ3 cutoff·feature·model·metric은 학습 game 내부 검증으로 확정한 다음 held-out game을 한 번 평가한다. 모든 RQ3 선택이 끝난 뒤 전체 코호트의 RQ2 설명 결과를 따로 제시할 수 있지만, 거기서 새로 발견한 패턴을 같은 held-out game에서 독립적으로 확인했다고 쓰지 않는다. 이미 전체 자료의 RQ2 label을 보고 RQ3 설계를 조정했다면 독립 평가에는 새 game이 필요하며, 확보하지 못하면 RQ3 결과를 exploratory로 표시한다. 이 순서는 RQ1→RQ2→RQ3이라는 연구 질문의 흐름과 양립한다.

**희소 zone 평가 gate:** 13개 class의 번호 체계와 raw→분석 label 매핑을 먼저 고정한다. 학습 game에 없는 class는 해당 fold에서 학습할 수 없고, 평가 game에 없는 class의 recall은 그 fold에서 정의되지 않는다. Fold마다 class를 조용히 삭제하거나 label을 재번호화하지 않는다. 평가 전에 전체 13-class 공간, 확률 출력의 class 순서, macro-F1 집계에서 support가 0인 class의 처리 규칙, log loss 계산 가능 조건을 명시한다. Group split에서 반복적으로 학습 class가 비면 split 가능성과 모델·지표의 해석 범위를 먼저 재검토하고, 보조 안/밖 결과를 병기한다. 이를 근거 없이 13-zone 목표를 변경하거나 유리한 fold만 보고하지 않는다.

1. **입력 audit:** 전처리 완료본을 받아 manifest·NPZ key·`pitch_uid`/영상 자산 수·`game_pk` coverage/충돌·포심·`zone_source_raw` 번호 체계/매칭률·event/DTW QC 비율을 기록한다. 현재 약 3,000개나 `zone` 매칭을 확인한 상태가 아니다. 보고된 `field_status`, `identity_evidence_json`, `context_enrichment_json`도 필요한 항목을 직접 검증한다.
2. **Stage 0 gap:** 원본 full-FPS 17관절과 원래 timestamp/frame index를 완료 산출물에서 보존하고 `video_id`로 `clean/norm/path`까지 추적할 수 있게 한다. 현재 압축본은 `A_uncal`과 원본 17관절을 싣지 않으므로 계산 위치 또는 pack 확장을 결정한다.
3. **Pilot:** 서로 다른 game/view와 좋은·나쁜 품질 투구를 골라 affine 전후 skeleton·angle·relative distance·event·time map을 시각적으로 비교한다. game 간 차이가 줄어도 game 안 투구 차이가 인위적으로 사라지지 않는지 확인한다.
4. **Registry와 extractor:** O01–O23와 G/T 후보를 계산한다. 각 후보의 mask·단위·정의·코드 버전을 저장하고 수학적 invariant(예: O03 상수)로 구현 오류를 점검한다. 기존 `analysis/plot_single_pitch_angles.py`와 `summarize_angle_quality.py`의 오른쪽 elbow·왼쪽 knee 계산/품질 검사를 참고한다.
5. **분할 고정과 RQ1:** RQ2의 label 결과로 RQ3 후보를 정할 가능성이 있다면, zone·game audit 직후 위 절차대로 RQ3 held-out game을 먼저 고정한다. 정렬 feature의 시점별 분산, game 안/간 분해와 실제 timing을 분석한다. Game 동일 비중 요약을 주 결과로 두고 투구 수 가중 요약을 sensitivity analysis로 확인한다. 투구별 signed deviation·거리·timing 편차와 QC를 RQ2 후보로 전달한다. RQ3에 재사용하는 대표 궤적과 선정 결과는 학습 game 안에서 다시 계산한다.
6. **RQ2·RQ3:** 위의 zone label 계약과 RQ2 주/보조 질문을 기준으로 실제 zone·game 분포를 점검하고 주 검정 가능성을 결정한다. RQ2의 label 기반 발견을 RQ3 설계에 쓰는 분석은 RQ3 학습 game 안으로 제한한다. RQ3에서는 예측 시점·평가 프로토콜을 확정한 후 모델 ablation을 수행한다. pre-release DTW/이벤트/affine의 미래 정보 사용 여부를 검사한다.
7. **결정 기록·공유:** affine, DTW, 품질 cutoff, label, RQ3 예측 시점·평가 등 결과에 영향을 주는 선택은 아래 결정 기록 양식으로 남긴다. 실제 데이터가 드러낸 제약으로 설계가 바뀌면 [설계 요약](project_design.md), [설계 설명](project_design_detailed.md), 이 handoff와 기존 연구계획서/README에서 충돌하는 설명을 같이 고친다. 계획과 관측 결과를 동일한 문장으로 혼합하지 않는다.

### 설계 결정 기록 양식

결정을 내리기 전에 비교 후보, 적용할 동일 표본·group 분할, 관찰할 품질 지표와 RQ별 결과, 주장이 성립하기 위한 조건을 적는다. Pilot에서는 각 후보의 유효 game/투구 수, 제외 이유, 대표 그림과 핵심 수치, 기준/affine/결측 처리에 대한 민감도를 함께 보고 판단한다. 수치 cutoff는 pilot 분포와 제외 비율을 근거로 정한다. Test label·성능을 기준으로 preprocessing이나 feature 후보를 고르면 평가가 낙관적으로 치우치므로, 모델 관련 선택은 training fold 내부에서만 확정한다.

각 결정 항목에는 `decision_id`, 질문과 적용 범위, 후보안, 사용한 자료·버전·group 및 분할, 사전 판단 기준, 비교 결과 파일/그림, 채택안, 제외한 대안의 이유, RQ별 영향과 재분석 필요 여부, 남은 불확실성, 결정자·날짜를 남긴다. 결과가 서로 충돌하면 우선한 기준과 그 이유를 명시한다. 미정 상태에는 담당자와 pilot 완료 조건을 적고, **결정 후에는 이 문서와 설계 설명의 해당 절을 갱신해 팀에 공유한다.** 기존 결정을 바꾸면 이전 결과의 유효성도 점검하고 변경 이력을 남긴다. 구현 세부 선택의 자율성은 유지하되 팀원이 같은 근거로 선택을 재현할 수 있어야 한다.

## 11. 참고문헌과 각 근거의 범위

- [Osawa et al., *Applied Sciences* 2025](https://doi.org/10.3390/app152212155): 12개 주요 2D 관절에서 거리·angle·ratio·area를 계산한 phase classification. 우리 location 예측의 feature 중요도 검증은 아님. 원문 PDF: `docs/related_work/Automated Classification of Baseball Pitching Phases Using Machine Learning and AI-Based Posture Estimation.pdf`.
- [Glanzer et al., *Sports Biomechanics* 2021](https://pubmed.ncbi.nlm.nih.gov/31449438/): pitching kinematics variability와 pitch location consistency. 정밀한 측정 환경의 결과를 2D proxy로 직접 치환하지 않음.
- [Kusafuka et al., *Frontiers in Sports and Active Living* 2020 — release parameters](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2020.00036/full): ball release parameter와 위치. Keypoint 손목 proxy의 직접 근거는 아님.
- [Kusafuka et al., *Frontiers in Sports and Active Living* 2020 — hand dynamics](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2020.579377/full): 관절 간 공변화가 손 움직임 안정성에 기여할 수 있음. 본 연구의 2D 계산 가능성은 별도 확인.
- [Deriso & Boyd, *Optimization and Engineering* 2022](https://stanford.edu/~boyd/papers/gdtw.html): DTW를 시간 변환 함수로 해석하는 방법론적 근거. 본 프로젝트의 T06/T07 수식은 현재 path 구조에 맞춘 설계 제안.
- [OpenCV camera projection documentation](https://docs.opencv.org/5.0/main_modules/d_projection.html), [camera-view 2D angle validation study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11819822/): 2D 시점 변화와 관절 angle 해석의 한계.
- [Lee, *Journal of Sports Analytics* 2022](https://journals.sagepub.com/doi/pdf/10.3233/JSA-200559): game context로 pitch type·location을 예측한 사례. 현재의 pose 입력·13-zone·game 분할과 달라 보고된 성능을 직접 baseline으로 쓰지 않는다.
- [Manzi et al., *Journal of Orthopaedics* 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11043625/): 실험실 3D motion capture로 strike/ball을 분류한 사례. 2D 중계 영상의 13-zone 결과와 수치 비교하지 않는다.
- [Bright et al., CVPR Workshop 2026](https://openaccess.thecvf.com/content/CVPR2026W/CVsports/papers/Bright_Interpretable_Pre-Release_Baseball_Pitch_Type_Anticipation_from_Broadcast_3D_Kinematics_CVPRW_2026_paper.pdf): 방송 영상의 pose·biomechanics·temporal delta를 비교한 방법 참고. Target은 pitch type이고 3D pose를 사용해 직접적인 location baseline은 아니다.
- [Mousavi & Sørensen, *Econometrics and Statistics* 2017](https://www.sciencedirect.com/science/article/pii/S2452306216300211): 곡선형 입력에 대한 multinomial functional regression의 방법 참고. 이 프로젝트에 필요한지 여부는 실제 sample·game 수와 단순 모델의 결과로 판단한다.

## 부록. 팀이 보고한 실제 추출본 필드 전체 목록

2026-11-05에 프로젝트 리더가 팀원에게 전달받아 공유한 필드 이름을 **원래 묶음과 표기 그대로** 보존한다. 같은 이름이 여러 묶음에 반복되는 것은 전달 내용의 중복이며, 하나의 파일에 모든 열이 함께 있다는 뜻은 아니다. 파일별 schema·값·의미는 실제 자료에서 확인해야 한다. 특히 `zone_source_raw`가 실제 어느 번호 체계인지, `release_event_*`가 어떤 알고리즘/수동 검토에서 나온 시점인지, `context_enrichment_json`에 실제 통과 좌표가 있는지는 아직 확인되지 않았다.

### 1. 투구·경기 식별

```text
pitch_uid, play_id, game_pk, at_bat_number, pitch_number,
statsapi_at_bat_index, at_bat_numbering_method, play_event_index,
game_date, season
```

### 2. 투수·타자·구종

```text
pitcher_mlbam_id, pitcher_name_source, batter_mlbam_id,
batter_name_source, p_throws, stand, pitch_type_raw,
pitch_type_normalized
```

### 3. 투구 당시 상황·점수

```text
balls, strikes, outs_when_up, inning, inning_topbot,
on_1b, on_2b, on_3b, home_score, away_score,
bat_score, fld_score
```

### 4. 팀·구장·결과·존

```text
home_team, away_team, fielder_2_mlbam_id, venue_mlb_id,
venue_name_source, pitch_result_source, zone_source_raw
```

### 5. 출처·join 근거

```text
source_row_id, source_split, identity_method,
identity_evidence_json, context_enrichment_json, source_dataset,
source_record_id, source_version, retrieved_at_utc, field_status
```

### 6. 카탈로그·영상 연결

```text
catalog_pitch_uid, catalog_video_asset_id, video_asset_id, video_id,
pitcher, pitcher_id_value, pitch, date, video_link, source_url,
camera_view, camera_view_source, group_key, video_url_valid,
catalog_target_source
```

### 7. 투구·영상 식별 및 출처

```text
video_id, pitch_uid, video_asset_id, play_id, game_pk,
pitcher_mlbam_id, at_bat_number, pitch_number, p_throws,
pitcher, pitch, date, season, group_key, group_key_source,
video_link, resolved_video_url, video_sha256, video_bytes,
camera_view, camera_view_source
```

### 8. 실행·장면 선택

```text
inference_version, extraction_mode, run_id, extraction_fingerprint,
shot_first_candidate_shot_count, shot_first_selected_shot_id,
shot_first_selected_camera_view, shot_first_camera_view_source,
shot_first_camera_view_confidence, shot_first_camera_view_reason,
shot_first_tracking_switch_frames, clip_scene_filter_enabled,
clip_scene_filter_version, clip_scene_checkpoint,
clip_scene_cut_threshold, clip_scene_studio_shot_count,
clip_scene_field_shot_count, clip_scene_review_shot_count,
status, extraction_complete, extraction_execution
```

### 9. 포즈 품질·QC

```text
pose_valid_ratio, pose_valid_keypoint_ratio,
pose_confident_frame_ratio, video_processing_wall_seconds,
pose_confident_joint_ratio, throwing_arm_confident_ratio,
pose_quality_status, pose_qc_status, pose_measurement_status,
qc_config_version, qc_thresholds_json, qc_decision, qc_reasons,
throwing_arm_usable_valid_ratio, throwing_arm_contiguous_valid_ratio,
out_of_bounds_joint_ratio, out_of_bounds_joint_flag,
joint_motion_outlier_count, joint_motion_outlier_frames_json,
joint_motion_max_body_lengths_per_sec,
joint_motion_outlier_threshold_body_lengths_per_sec,
bone_length_anomaly_count, bone_length_anomaly_frames_json,
pose_joint_schema, pose_joint_order_json
```

### 10. 손·신체 부위·추적

```text
throwing_hand, throwing_hand_status, joint_confident_ratio,
throwing_arm, glove_arm, stride_leg, pivot_leg,
throwing_arm_joint_triplet_valid_ratio,
glove_arm_joint_triplet_valid_ratio,
left_arm_joint_triplet_valid_ratio,
right_arm_joint_triplet_valid_ratio,
stride_leg_triplet_valid_ratio,
pivot_leg_triplet_valid_ratio,
left_leg_triplet_valid_ratio,
right_leg_triplet_valid_ratio,
tracking_id_switch_risk, camera_view_review_required
```

### 11. 프레임·release·모델

```text
pose_qc_scene_cut_count, keypoint_file, detection_file,
detection_trace_scope, segment_semantics, release_event_frame,
release_event_timestamp_sec, release_event_manual_review_status,
release_event_evidence_json, temporal_validation_status,
detector_model_revision, detector_processor_revision,
pose_model_revision, pose_processor_revision,
detector_preprocessing_requested, detector_preprocessing_mode,
detector_preprocessing_backend,
detector_preprocessing_fallback_reason
```

### 12. 영상 시간축·크기·segment

```text
timestamp_source, time_base_num, time_base_den, fps, fps_status,
width, height, original_frame_count, raw_frame_count,
segment_start_frame, segment_end_frame, segment_duration_seconds,
declared_frame_count, decoded_frame_count,
decode_mismatch_review_required, source_seek_retry,
segment_duration_source, segment_quality_score,
competitor_segment_quality_score, pitcher_detection_success_rate,
detector_miss_ratio, mean_keypoint_confidence,
throwing_arm_missing_ratio, scene_cut_count,
segment_selection_method, segment_review_required,
review_reasons, release_detection_status, qc_error, error
```
