# 쿠에토·사마자 영상 다운로드 403 진단 — 2026-11-30

## 관측 결과

- 이전 추출은 별도 tmux 세션 `pitch_tipping_cueto_samardzija_20261126`에서 실행됐다. 서버의 `workflow.exit` 및 두 선수 `extraction.exit`는 0이고 처리 로그는 각각 5,069/5,069, 4,352/4,352다. 이 수치는 시도 완료이며 개별 성공을 뜻하지 않는다.
- 쿠에토는 첫 HTTP 403 이전에 2,036건이 성공했고 이후 성공이 없었다. 전체 실패 3,033건 중 3,013건이 영상 CDN `sporty-clips.mlb.com`의 403이다. 사마자 4,352건은 모두 실패했고 그중 4,342건이 같은 CDN 403이다. 상세 행은 각 원본 ZIP의 `raw/manifest.csv`에 보존돼 있다.
- 2026-11-30 서버에서 이전 실패 영상 두 건과 이전 성공 영상 한 건을 기존 추출기와 동일한 HTTP 요청 설정으로 소량 검사했다. 세 Baseball Savant 페이지 모두 HTTP 200, 세 영상 요청 모두 Cloudflare의 차단 안내 HTML과 HTTP 403을 반환했다. 예시 Ray ID: `a626199ecbe0316a-ICN`.
- 같은 실패 영상 두 건과 과거 성공 영상 한 건의 페이지·1바이트 Range 요청을 Mac에서 별도로 검사했을 때 모두 페이지 200, 영상 206이었다. 이는 해당 시점의 소량 표본이며 다른 모든 영상의 접근성이나 서버 차단 원인을 증명하지 않는다.
- 서버에는 기존 학습 Python 프로세스가 보이지 않았고, 진단 시 GPU 사용률 0%, 연산 프로세스 없음, 메모리 기본 점유 107 MiB였다. 진단은 CUDA를 초기화하지 않았다.

## 결론과 한계

현재 서버의 영상 요청은 Cloudflare 보안 서비스에서 차단된다. 추출 프로세스가 tmux 연결 종료로 중단된 것이 아니며, game_pk 결측이나 포즈 모델 오류가 403의 직접 원인이라는 증거도 없다.

차단 안내는 보안 정책이 요청을 차단했다고 설명하지만 발동한 정확한 규칙, 지속시간, 요청량 또는 IP와의 관계를 공개하지 않는다. 최초 실패가 성공 구간 뒤에 연속적으로 발생한 것은 사실이지만, 요청량 제한이라고 단정할 수 없다. [Cloudflare 공식 403 설명](https://developers.cloudflare.com/support/troubleshooting/http-status-codes/4xx-client-error/error-403/).

## Mac 후속 실험 · 2026-11-30 10:45–10:46 KST

추출 ZIP의 실제 HTML 파서만 Python으로 읽어 사용했다. 정상 GET에서는 응답 스트림 앞 16바이트, 범위 GET에서는 0–15바이트에서 MP4의 `ftyp` 표시를 검사했다.

| 표본 | Baseball Savant 페이지 | 영상 응답 | 확인 사항 |
| --- | --- | --- | --- |
| 과거 403 두 건, 선수별 1건 | 200 | 일반 GET 200, 범위 GET 206 | 과거 기록과 같은 CDN URL, MP4 헤더 확인, CDN 캐시 HIT |
| 과거 성공한 쿠에토 영상 1건 | 200 | 범위 GET 206 | 당시 URL과 같고 MP4 헤더 확인 |
| 앞선 실험에 쓰지 않은 과거 403 두 건, 선수별 1건 | 200 | 일반 GET 200 | Python requests 사용, 과거 기록과 같은 URL, MP4 헤더 확인, CDN 캐시 MISS |
| 과거 MP4 링크 미발견 쿠에토 영상 1건 | 200 | 요청 단계 없음 | 보관된 파서로 같은 증상 재현 |

- 첫 403은 쿠에토 manifest의 2,049번째 행에서 나타났다. 이후 403이 시즌 2016–2023 및 네 구종 모두에서 나왔다. 작업은 영상당 최대 3회 시도하며 HTTP 403도 재시도하는 코드였다. manifest 행 번호는 동시 다운로드를 포함한 실제 HTTP 요청 횟수와 다르다.
- 다르빗슈 SL의 1,698건 작업은 동일한 추출기 파일 SHA-256과 동시 다운로드 4개 설정으로 실행됐고 403이 0건이었다. 이 설정만으로 항상 재현되는 차단은 관측되지 않았다.
- 표본에서는 링크 만료, MP4 파싱 오류, 범위 요청에만 허용되는 응답, 기존 CDN 캐시에서만 가능한 접근으로 403을 설명할 수 없었다. 이전 서버의 소량 검사 자체도 차단됐으므로 해당 순간의 높은 동시 요청량 없이도 차단이 재현됐다. 집계한 자료만으로 발동 조건을 구별할 수 없다. [Cloudflare 보안 FAQ](https://developers.cloudflare.com/waf/troubleshooting/faq/).

## 재개 조건

서비스 운영자에게 서버 접근 차단과 Ray ID를 전달해 정식 허용 또는 원인을 확인한다. 허용된 접근이 복구되거나 합법적으로 사용 가능한 대체 원본이 확인되면, 서버에서 소량으로 원본 URL 접근성을 재확인한 뒤 기존 성공 산출물·checkpoint·fingerprint를 보존하면서 실패 건만 버전을 구분해 재추출한다. 재추출 전 GPU가 다른 학습에 사용 중인지 확인하고, 요청에 따라 분리된 tmux에서 실행한다. 대량 재시도나 차단 회피는 하지 않는다.

## 후속 확인

- 서버에서 과거 성공 영상 한 건과 실패 영상 두 건을 다시 확인한 결과, 세 Baseball Savant 페이지는 200이었고 영상 CDN은 모두 Cloudflare 차단 페이지와 403을 반환했다.
- MLB 공개 경기 콘텐츠 API는 예시 경기 662752와 490513에서 모두 200으로 응답했지만, 해당 예시 투구의 `play_id`와 일치하는 영상 참조를 제공하지 않았다. 이는 두 예시에 대한 결과이며 전체 경기에서 같은 결과라는 뜻은 아니다.
- Mac 작업공간의 `timeseriesdataset/output` 및 그 안의 ZIP 7개에서 MP4·MOV·MKV 원본 영상을 찾지 못했다. 이 범위에서 캐시를 이용해 실패 투구를 복구할 수 없다.

## IP 변경 결과와 원본 확보 경로

- 서버에서 Mac 출구를 사용하는 임시 SSH 연결의 외부 IP가 실제로 바뀐 것을 확인했다. 쿠에토 한 투구(`game_pk=661464`)의 동일한 CDN URL과 범위 요청은 서버 기본 연결, Mac 경유, Mac 직접 연결에서 모두 403이었다. 이전 Mac 표본 중에는 성공 사례도 있었으므로, 이 결과는 외부 IP만으로 접근 여부를 설명하기에 부족하다. 차단을 판단한 규칙은 MLB 운영자가 당시 Ray ID를 Cloudflare 보안 기록과 대조할 수 있다. [Cloudflare Ray ID 문서](https://developers.cloudflare.com/fundamentals/reference/cloudflare-ray-id/)
- 사마자의 `game_pk=446898` 및 `491110`과 날짜와 대진이 맞는 경기 다시보기 게시물을 찾았다. 두 경기에서 누락된 52건과 41건 모두 저장된 PBP에 `play_id`, 투구 시각, 이닝과 카운트가 있다. 이용 가능한 경기 파일을 확보하면 이 정보와 영상의 득점판을 교차 확인해 투구를 찾을 수 있다. 중계 지연과 편집 때문에 PBP 시각을 영상 타임코드로 그대로 사용하는 것은 검증되지 않았다. 무료 시청이 학습용 다운로드 권한을 확인해 주지는 않는다. [2016-04-06 경기](https://www.youtube.com/watch?v=C4I6xDZa7hs) · [2017-06-16 경기](https://www.youtube.com/watch?v=1rKQRX6Q2UU) · [YouTube 이용약관](https://www.youtube.com/t/terms)
- 원본 영상이 이미 있는 팀이나 기관으로부터 연구 사용이 허용된 파일을 받는 경로와, [MLB Footage Licensing](https://www.mlb.com/official-information/about-mlb)에 무상 연구용 파일 또는 공식 다운로드 링크를 요청하는 경로를 확인했다. 서버 IP와 계정 정보 없이 투구 식별자와 원하는 이용 범위만 보낼 수 있다. 무료 제공과 이용 허가는 아직 확인되지 않았다. [미발송 문의 초안](../timeseriesdataset/output/pitch_tipping_recovery_20261130_v1/mlb_footage_inquiry_draft.md)

## 재분석 및 단일 재검증 · 2026-11-30

- 보관된 원본 manifest에서 쿠에토의 첫 CDN 403은 5,069개 중 2,049번째 행이다. 그 전까지 2,036건이 영상 처리에 성공했고, 이후 구간에서 CDN 403이 3,013건 발생했다(나머지 8건은 다른 오류). 사마자는 4,352건 중 CDN 403이 4,342건, MP4 링크 미발견이 10건이다.
- 실행 설정은 다운로드 worker 4개와 look-ahead 4개였다. 다운로드 구현은 각 영상마다 Baseball Savant 페이지와 MP4를 요청하고, 403도 포함해 영상당 최대 3회 재시도한다. 따라서 동시성·대량 접근·403 이후 재시도가 누적 차단을 유발했을 가능성이 가장 높다. 단, manifest는 요청 시각이나 Cloudflare 규칙 ID를 저장하지 않아 임계 속도나 정확한 차단 규칙은 계산할 수 없다. 동일한 설정의 다르빗슈 SL 실행 1,698건에서 403은 없었으므로, 설정만으로 차단이 항상 재현되지는 않는다.
- 07:32–07:33 UTC 서버에서 서로 다른 두 MP4 URL에 각각 16바이트 Range 요청을 한 번씩만 보냈다. 과거 성공 URL(`game_pk=661464`)은 `206 video/mp4`, `CF-Ray a62828e9189f6953-ICN`, `MISS`; 과거 403 URL(`game_pk=662752`)도 `206 video/mp4`, `CF-Ray a62829980e952f83-ICN`, `HIT`였다. 07:39 UTC Mac에서 같은 과거 403 URL을 한 번 확인한 결과도 `206 video/mp4`였다. 따라서 해당 시각들에는 표본 주소가 서버와 Mac에서 제공됐고, 과거의 영구적인 영상별 차단이나 영구 IP 차단으로 설명되지 않는다. 이 검사는 범위 요청 세 건뿐이며 전체 GET이나 대량 다운로드 성공을 보장하지 않는다. 현재 egress IP는 재확인하지 않았다.
- 결론: **확정된 직접 원인은 영상 CDN 앞의 Cloudflare 보안 차단이며, 가장 가능성 높은 유발 요인은 대량·동시 자동 요청에 대한 일시적 rate/bot 보안 정책이다.** IP 평판 또는 다른 WAF 조건도 배제되지 않는다. 실제 발동 정책을 확정하려면 MLB 운영자가 요청 시각과 `CF-Ray`를 Cloudflare Security Events/로그에서 조회해야 한다. Cloudflare는 Ray ID를 보안 이벤트의 요청 정보와 대조하는 방법을 안내한다. [Ray ID 조회](https://developers.cloudflare.com/fundamentals/reference/cloudflare-ray-id/) · [보안 이벤트](https://developers.cloudflare.com/waf/analytics/security-events/) · [Rate limiting 규칙](https://developers.cloudflare.com/waf/rate-limiting-rules/)

## 원본 재추출 재개 시도 · 2026-11-30

- 실행 직전 서버 GPU는 0%, 기본 메모리 107 MiB, 연산 프로세스 0개였다. 서버의 두 dry-run은 쿠에토 3,033건과 사마자 4,352건을 각각 선택했고 URL 누락이나 orphan asset은 0건이었다.
- `pitch_retry_20261130` 전용 tmux에서 모델 revision을 고정하고 오프라인으로 시작했다. 다운로드 worker와 look-ahead를 각각 1로 낮췄다. 403/429 시 중단하는 감시를 켰다.
- 전체 후보 CSV에서 쿠에토 3,033건과 사마자 4,352건 모두 `game_pk`와 `play_id`가 채워져 있었다. 쿠에토 raw manifest의 32행도 `game_pk`, `play_id`, `pitch_uid`, `video_asset_id`가 모두 채워져 있어 빈 경기 ID는 0건이다.
- 실제 영상 요청은 쿠에토 3,033건 중 31건 처리 시점에 다시 403을 반환해 감시가 작업을 중단했다. 남은 매니페스트 32행은 모두 실패였고 21건이 CDN 403, 11건이 기타 실패였다. 포즈 NPZ와 탐지 파일, 영상 캐시는 생성되지 않았다. 사마자 추출은 시작하지 않았다.
- 종료 후 GPU는 0%, 107 MiB, 연산 프로세스 0개였다. 임시 감시 스크립트와 빈 tmux는 정리했으며, 실패 근거인 manifest와 로그는 보존했다. 단일 MP4 전체 다운로드가 성공했더라도 여러 원본 URL의 일괄 접근은 현재 복구되지 않았음을 확인했다.
