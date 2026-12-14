# Picklebot-2M 영상 추출 가능성 시험

시험일: 2026-12-02 KST  
범위: Picklebot-2M의 기존 서버 메타데이터와 쿠에토·사마자 대상 목록을 대조하고, 대상 영상 한 건의 MP4를 서버에서 전량 스트리밍 검증했다. 모델·GPU는 사용하지 않았다.

## 대상 목록 대조

서버에 이미 저장된 Picklebot-2M Parquet 3개 shard에서 `play_id`와 구종을 대조했다.

| 투수 | 대상 목록 | 2M에서 정확히 찾은 play_id | 구종 불일치 |
| --- | ---: | ---: | ---: |
| 쿠에토 | 3,033 | 3,033 | 0 |
| 사마자 | 4,352 | 4,352 | 0 |

## 제한된 실제 영상 요청

- 서버의 별도 tmux 세션에서 기존 추출기와 같은 User-Agent·Referer·Accept 동작을 사용했다. 한 URL당 재시도하지 않았고, 첫 영상 403에서 시험을 중단했다.
- 쿠에토 `game_pk=716653`, `play_id=497157ad-04d1-4d33-85e5-3fbf5f0987b7`, 구종 SI를 시험했다.
- Picklebot-2M의 Baseball Savant 페이지: HTTP 200, `CF-Ray: a6330c804a82ea03-ICN`.
- 페이지가 가리킨 `sporty-clips.mlb.com` MP4: HTTP 403, `Server: cloudflare`, HTML 차단 응답, `CF-Ray: a6330c83fe1f316a-ICN`.
- 영상 바이트는 받지 못했다. 사마자는 첫 대상에서 403이 재현되어 추가 요청하지 않았다.

## 결론

Picklebot-2M은 목표 7,385개의 메타데이터 링크를 모두 포함하지만 MP4를 제공하지 않는다. 이 링크를 따라가면 실제 파일 요청은 MLB 영상 CDN으로 가며, 이번 서버 시험에서도 403이 재현됐다. 따라서 **Picklebot-2M만으로는 현재 서버에서 원본 영상 추출이 되지 않는다.**

Picklebot-130K에는 Hugging Face의 28.4 GB `picklebot_130k.tar.xz` 영상 아카이브가 별도로 있다. 해당 아카이브는 이미 372개 대상과 메타데이터가 맞았고, 실제 파일은 4개만 검증됐다. 이 영상은 224×224·15fps 가공본이므로 원본 추출 결과와 동일하지 않다. [130K 아카이브 파일](https://huggingface.co/datasets/hbfreed/Picklebot-130K/tree/main) · [이전 매칭 요약](../timeseriesdataset/output/pitch_tipping_recovery_20261130_v1/README.md)

## 프로세스 및 정리

- 서버에서 만든 전용 probe tmux 세션은 결과 확인 뒤 종료했다. 기존 `pitch_tipping_polite_resume_20261201` 세션은 `bash`/`sleep` 대기 상태로 남아 있어 변경하지 않았다.
- 확인 시점에 Mac과 서버에서 활성 다운로드 프로세스는 발견되지 않았다.
- 이 시험은 영상 파일을 저장하지 않았고, GPU·모델·전체 다운로드를 사용하지 않았다.
