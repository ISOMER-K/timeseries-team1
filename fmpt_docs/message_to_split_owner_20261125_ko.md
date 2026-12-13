창민님, 다르빗슈 FF–SL 투구 목록 정리해서 보내요. (README 에 자세히 적어 뒀어요)

- `pitch_list.csv`: FF/ST 4,061개 전부, 투구별 `game_pk` · 구종 · 포함 여부 · 제외 사유
- `game_counts.csv`: 경기별 FF/SL 수
- `link_audit.csv`: 연결 점검 (중복 · 충돌 0, 결측은 keypoint 추출 실패 115개뿐)

다르빗슈는 SL 이 없고 슬라이더가 전부 ST 로 들어가 있어서 ST 를 SL 로 쓰고 있어요.
`game_pk` 는 데이터셋에 비어 있어서 MLB 등판 기록으로 찾고 검증했어요 (183경기 전부 확인).

split 부탁드릴 때 맞춰 주셨으면 하는 것만 적을게요.
1. 경기(`game_pk`) 단위로 나눠 주세요.
2. `bank_included = True` 투구가 있는 182경기 전체로 나눠 주세요. FS 조기 검출 제외는 split 받은 뒤 Development 경기만 보고 기준을 정할 거라서요.
3. 결과에 `game_pk`, `split` 열 넣어 주시고, 어느 split 을 Development 로 볼지 알려 주세요.
4. 참고로 시즌마다 FF:SL 비율이 꽤 달라서 시즌 · 구종 비율 층화도 고려해 주시면 좋을 것 같아요.

받으면 같은 경기가 두 split 에 들어가지 않았는지, 목록이랑 맞는지 확인해서 다시 알려 드릴게요.
