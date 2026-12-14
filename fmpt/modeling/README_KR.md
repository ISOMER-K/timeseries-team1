# FMPT RQ3 모델링

[English](README.md) | [한국어](README_KR.md)

`darvish_v9/`는 Darvish FF–ST·FF–SL의 입력 단계 비교와 후속 실험입니다. `multi/`는 이를 재사용해 Darvish ST–SL 및 Cueto의 세 구종 쌍으로 확장한 코드입니다. `reports/`에 당시의 계획·lock·평가 CSV를 보존했습니다.

주 ladder는 B0(빈도 기준), B1(경기 상황), P1(FS 자세), P2(PKH+FS), P3(중간 궤적 추가), P4(실제 소요 시간 추가), P4+B1입니다. 저장된 주요 RQ3 비교의 기본 bank는 A8입니다. 전처리의 M1–M5 이름과 모델링의 P1–P4는 서로 다른 입력 단계 표기이므로 `common.RUNG_MATRIX`와 `multi.data.RUNG_M`을 확인합니다.

## 저장된 결과

가장 빠른 확인 경로는 저장소 루트의 `python -m fmpt report`입니다. 외부 입력을 읽지 않습니다.

- [여섯 구종 비교 보고서](reports/multi_v3/README.md)
- [Darvish 최종 추가 모델](reports/darvish_v9/final/README.md)
- [최종 경기 재분할 기준](reports/splits/SPLIT_CRITERIA.md)

## 원본 실행 단계

원본 코드의 `val`은 train 내부 선택 후 validation·lock 생성을, `test`는 고정 설정으로 train+validation에 적합한 뒤 test 평가를 수행합니다. 예시:

```powershell
# 외부 입력과 별도 작업용 출력 구성이 준비된 경우
python fmpt/modeling/darvish_v9/run_validation.py
python fmpt/modeling/darvish_v9/run_test.py
python fmpt/modeling/multi/run_core.py cueto_ff_sl val
python fmpt/modeling/multi/run_core.py cueto_ff_sl test
```

이미 저장된 test에는 중복 실행 방지 기록이 있으므로 같은 report 폴더에 재실행하면 중단됩니다. 통합 확인을 위해 위 연구 명령을 다시 실행하지 않았습니다. 의존성은 `requirements.txt`, 입력 경로와 전체 순서는 [재현 안내](../../docs/reproduction_KR.md)를 따릅니다.

`legacy_splits/`에는 예전 Darvish FF–ST 분할 코드가 있습니다. 원래 FML 초기 코드 폴더에 같이 있었지만 target이 구종 분할이므로 이곳에 분리했습니다.
