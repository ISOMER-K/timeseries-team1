"""전처리의 전체 실행 순서를 한 곳에서 관리합니다.

이 파일은 단계별 코드를 차례대로 실행하는 진입점입니다.
좌표 정제·이벤트 검출·정규화·DTW 계산은 각 담당 파일에서 수행합니다.
선별부터 DTW까지 10개 작업을 순서대로 호출합니다.

실행 계획 확인 (자료 처리·폴더 생성 없음):
    python run_pipeline.py <원시 자료 폴더 또는 manifest CSV> <새 출력 폴더> --dry-run

전체 실행:
    python run_pipeline.py <원시 자료 폴더 또는 manifest CSV> <새 출력 폴더>

구종·시즌과 분석 세트 이름은 analysis_config.json 또는 --config로 지정합니다.
출력 목표 FPS는 30fps입니다.
여러 투수가 들어오면 pitcher 열별 독립 실행으로 집계·정규화·DTW 기준을 분리합니다.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import importlib.util
import hashlib
import json
import os
import shlex
import subprocess
import sys


CODE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = CODE_DIR / "analysis_config.json"


@dataclass(frozen=True)
class Step:
    """작업 이름과 셸을 거치지 않고 전달할 명령 인자 목록입니다."""
    name: str
    command: tuple[str, ...]



def load_analysis_config(path=None):
    """JSON 설정을 읽고 오타·빈 조건·중복 세트 이름을 검사합니다."""
    path = DEFAULT_CONFIG if path is None else Path(path).expanduser().resolve()
    try:
        config = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"분석 설정을 읽을 수 없습니다: {path}: {exc}") from exc
    if not isinstance(config, dict) or set(config) - {"version", "description", "analysis_sets"}:
        raise ValueError("설정에는 version, description, analysis_sets만 사용할 수 있습니다.")
    if type(config.get("version")) is not int or config["version"] != 1:
        raise ValueError("설정 version은 정수 1이어야 합니다.")
    if "description" in config and not isinstance(config["description"], str):
        raise ValueError("설정 description은 문자열이어야 합니다.")
    rules = config.get("analysis_sets")
    if not isinstance(rules, list) or not rules:
        raise ValueError("analysis_sets에 분석 세트 조건을 하나 이상 지정하세요.")
    names = set()
    for index, rule in enumerate(rules, 1):
        prefix = f"analysis_sets의 {index}번째 조건"
        if not isinstance(rule, dict) or set(rule) != {"name", "pitch_types", "seasons", "fps_group"}:
            raise ValueError(f"{prefix}: name, pitch_types, seasons, fps_group을 모두 지정하세요.")
        name = rule["name"]
        if not isinstance(name, str) or not name.strip() or name != name.strip() or name in {"other", "excluded"} or name in names:
            raise ValueError(f"{prefix}: 세트 이름이 비었거나 중복·예약된 이름입니다.")
        names.add(name)
        pitches = rule["pitch_types"]
        if pitches is not None:
            if not isinstance(pitches, list) or not pitches or any(not isinstance(p,str) or not p or p != p.strip() or p != p.upper() for p in pitches):
                raise ValueError(f"{prefix}: pitch_types는 FF, SI 같은 대문자 코드의 목록 또는 null이어야 합니다.")
            if len(set(pitches)) != len(pitches):
                raise ValueError(f"{prefix}: 구종 코드가 중복됐습니다.")
        seasons = rule["seasons"]
        if seasons is not None:
            if not isinstance(seasons, list) or not seasons or any(type(y) is not int or not 1900 <= y <= 2100 for y in seasons):
                raise ValueError(f"{prefix}: seasons는 연도 정수 목록 또는 null이어야 합니다.")
            if len(set(seasons)) != len(seasons):
                raise ValueError(f"{prefix}: 시즌이 중복됐습니다.")
        if rule["fps_group"] not in ("high", "low", "any"):
            raise ValueError(f"{prefix}: fps_group은 high, low, any 중 하나여야 합니다.")
    return config


def build_plan(raw, output, code_dir=CODE_DIR, config_path=None):
    """파일을 읽거나 만들지 않고 처리 순서에 따른 실행 계획을 구성합니다."""
    raw, output, code_dir = Path(raw), Path(output), Path(code_dir)
    work = output / "tables" / "work"

    def step(name, script, *args):
        return Step(name, tuple(map(str, [sys.executable, "-B", code_dir / script, *args])))

    config_args = [] if config_path is None else ["--config", config_path]
    return [
        step("동작 기반 1차 분류", "selection.py", "triage", raw, work / "triage.csv"),
        step("선별용 예비 이벤트 검출", "preliminary_events.py", raw, work / "triage.csv", work / "events_v0.csv"),
        step("화면 구도·품질 지표 계산", "selection.py", "metrics", raw, work / "s1_metrics.csv"),
        step("선별 지표·이벤트 결합", "selection.py", "build", work / "s1_metrics.csv", work / "triage.csv", work / "events_v0.csv", work / "s1_work.csv"),
        step("최종 표본 선별", "selection.py", "select", raw, work / "s1_work.csv", work / "events_v0.csv", output, *config_args),
        step("좌표 정제·30fps 통일", "s2_clean.py", raw, output / "tables" / "s1_selection.csv", output, "30"),
        # 정규화에 이벤트 위치가 필요하므로 이벤트 검출(3단계) 후 정규화(4단계)를 실행합니다.
        step("정제 후 이벤트 검출", "s3_events.py", output / "clean", output / "tables" / "s2_summary.csv", output),
        step("기존 좌표 정규화 단계", "s4_normalize.py", output),
        step("전처리 결과 압축 저장", "pose_io.py", "pack", output, output / "pose_30fps.npz"),
        step("DTW 시간 정렬", "s5_dtw.py", output / "pose_30fps.npz", output / "tables" / "s3_events.csv", output / "dtw"),
    ]


def validate_paths(raw, output, code_dir=CODE_DIR):
    """입력과 실행 파일을 확인하고 기존 결과를 덮어쓰는 출력을 차단합니다."""
    raw = Path(raw).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    code_dir = Path(code_dir).resolve()
    if raw.is_file():
        if raw.suffix.lower() != ".csv":
            raise ValueError("입력 파일은 manifest CSV여야 합니다.")
        source_dir = raw.parent
    elif raw.is_dir():
        choices = [raw / n for n in ("manifest.csv", "clip_manifest.csv") if (raw / n).is_file()]
        if len(choices) != 1:
            raise ValueError("입력 폴더에 manifest CSV가 없거나 두 종류가 함께 있습니다. 사용할 CSV 경로를 직접 지정하세요.")
        source_dir = raw
    else:
        raise ValueError(f"입력이 없습니다: {raw}")
    if output == source_dir or output in source_dir.parents:
        raise ValueError("입력 폴더 또는 그 상위 폴더를 출력으로 사용할 수 없습니다.")
    if output == code_dir or output in code_dir.parents:
        raise ValueError("코드 폴더 또는 그 상위 폴더를 출력으로 사용할 수 없습니다.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("출력은 새 폴더 또는 빈 폴더여야 합니다. 기존 결과 폴더를 덮어쓰지 않습니다.")
    for step in build_plan(raw, output, code_dir):
        if not Path(step.command[2]).is_file():
            raise ValueError(f"실행 파일이 없습니다: {step.command[2]}")
    return raw, output



@dataclass
class PitcherRun:
    """한 투수에게 전달할 메타정보와 독립 입출력 경로입니다."""
    pitcher: str
    raw: Path
    output: Path
    manifest: object = None


def build_pitcher_runs(raw, output, metadata=None):
    """메타정보만 읽어 투수별 실행을 구성합니다. 좌표 읽기·파일 쓰기는 없습니다."""
    from input_data import read_manifest, pose_path
    raw, output = Path(raw), Path(output)
    if metadata is None:
        metadata = read_manifest(raw, check_files=False)
    if metadata.empty:
        raise ValueError("입력 메타정보에 투구가 없습니다.")
    if "pitcher" not in metadata or metadata.pitcher.isna().any() or metadata.pitcher.astype(str).str.strip().eq("").any():
        raise ValueError("모든 투구에 pitcher 식별 정보가 필요합니다.")
    pitchers = sorted(metadata.pitcher.unique())
    if len(pitchers) == 1:
        # 단독 투수는 지정된 입력·출력 경로를 직접 사용합니다.
        return [PitcherRun(str(pitchers[0]), raw, output)]
    runs = []
    for pitcher in pitchers:
        token = hashlib.sha256(str(pitcher).encode("utf-8")).hexdigest()[:16]
        directory = output / "by_pitcher" / ("pitcher_" + token)
        subset = metadata.loc[metadata.pitcher.eq(pitcher)].copy()
        # CSV를 다른 폴더에 저장해도 원시 NPZ를 찾도록 파일 경로만 절대 경로로 바꿉니다.
        subset["keypoint_file"] = subset.keypoint_file.map(
            lambda value: str(pose_path(raw, value)) if isinstance(value, str) and value.strip() else value)
        runs.append(PitcherRun(str(pitcher), directory / "input_manifest.csv", directory, subset))
    return runs


def prepare_pitcher_inputs(runs, output):
    """실제 실행에서만 투수별 입력 CSV와 투수-폴더 대응 목록을 저장합니다."""
    if len(runs) == 1:
        return
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mapping = []
    for run in runs:
        run.output.mkdir(parents=True, exist_ok=True)
        run.manifest.to_csv(run.raw, index=False, encoding="utf-8-sig")
        mapping.append({"pitcher": run.pitcher, "pitches": len(run.manifest),
                        "manifest": str(run.raw.relative_to(output)),
                        "output": str(run.output.relative_to(output))})
    (output / "pitcher_runs.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def print_plan(plan):
    """공백이 포함된 경로를 구분해 실행 순서를 표시합니다."""
    for index, step in enumerate(plan, 1):
        display = subprocess.list2cmdline(step.command) if os.name == "nt" else shlex.join(step.command)
        print(f"[{index}/{len(plan)}] {step.name}\n  {display}", flush=True)


def check_dependencies():
    """실제 실행 전에 같은 Python 환경의 필수 패키지 존재를 확인합니다."""
    missing = [name for name in ("numpy", "pandas", "scipy") if importlib.util.find_spec(name) is None]
    if missing:
        raise ValueError("현재 Python 환경에 필요한 패키지가 없습니다: " + ", ".join(missing))



def collect_preprocessing_tables(output):
    """각 단계의 표·요약 JSON을 tables/로 모읍니다. 저장된 파일은 덮어쓰지 않습니다."""
    output=Path(output).resolve()
    tables=output/'tables';tables.mkdir(parents=True,exist_ok=True)
    names=['s1_selection.csv','s1_reextract.csv','s1_review_sheet.csv','s2_summary.csv',
           's3_events.csv','s3_interval_ranges.csv','s4_validation.csv','s4_method_choice.json',
           's4_game_calibration.csv','s4_summary.csv']
    for name in names:
        source=output/name;destination=tables/name
        if not source.is_file():continue
        if source.resolve().parent!=output or not destination.resolve().is_relative_to(output):
            raise ValueError('전처리 표의 이동 경로가 결과 폴더를 벗어났습니다.')
        if destination.exists():raise ValueError(f'기존 전처리 표를 덮어쓰지 않습니다: {destination}')
        source.rename(destination)


def execute_plan(plan, output, analysis_config=None):
    """각 단계의 완료를 기다리며, 하나라도 실패하면 다음 단계로 넘어가지 않습니다."""
    (Path(output) / "tables" / "work").mkdir(parents=True, exist_ok=True)
    (Path(output) / "figures").mkdir(parents=True,exist_ok=True)
    if analysis_config is not None:
        (Path(output) / "tables" / "analysis_config_used.json").write_text(
            json.dumps(analysis_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for index, step in enumerate(plan, 1):
        print(f"\n[{index}/{len(plan)}] {step.name}", flush=True)
        try:
            subprocess.run(step.command, check=True, shell=False)
        finally:
            collect_preprocessing_tables(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description="기존 투구 포즈 전처리 순서 실행 (30fps)")
    parser.add_argument("raw", help="원시 자료 폴더 또는 manifest CSV")
    parser.add_argument("output", help="새 전처리 결과 폴더 (예: data/preprocessed/자료명_버전). 기존 결과는 덮어쓰지 않음")
    parser.add_argument("--dry-run", action="store_true", help="실행 순서만 표시 (처리·폴더 생성 없음)")
    parser.add_argument("--config", help="분석 세트 JSON 설정 (기본: 코드 옆 analysis_config.json)")
    args = parser.parse_args(argv)
    try:
        raw, output = validate_paths(args.raw, args.output)
        config = load_analysis_config(args.config)
        runs = build_pitcher_runs(raw, output)
        plans = [(run, build_plan(run.raw, run.output, config_path=run.output / "tables" / "analysis_config_used.json"))
                 for run in runs]
        print("분석 세트 우선순위: " + " → ".join(r["name"] for r in config["analysis_sets"]), flush=True)
        print(f"투수 {len(runs)}명: 각 투수를 독립 처리합니다.", flush=True)
        for run, plan in plans:
            print(f"\n투수: {run.pitcher} | 결과: {run.output}", flush=True)
            print_plan(plan)
        if args.dry_run:
            print("\n계획 확인만 완료했습니다. 자료 처리와 폴더 생성은 하지 않았습니다.")
            return 0
        check_dependencies()
        # 실제 실행에서만 입력 메타정보·우투수·필수 파일을 검사합니다.
        from input_data import read_manifest
        read_manifest(raw, profile="triage")
        prepare_pitcher_inputs(runs, output)
        for run, plan in plans:
            print(f"\n투수 독립 실행: {run.pitcher}", flush=True)
            execute_plan(plan, run.output, analysis_config=config)
    except subprocess.CalledProcessError as exc:
        if exc.returncode == 4:
            print(f"\n투수 {run.pitcher}: 표본 부족으로 현재 실행을 중단했습니다. 위 안내의 단계와 수량을 확인하세요.", file=sys.stderr)
            return 4
        print(f"\n단계 실행이 실패해 중단했습니다 (종료 코드 {exc.returncode}).\n명령: {exc.cmd}", file=sys.stderr)
        return exc.returncode if exc.returncode > 0 else 1
    except (ValueError, OSError) as exc:
        print(f"\n실행할 수 없습니다: {exc}", file=sys.stderr)
        return 1
    print("\n전체 전처리 호출이 완료됐습니다.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
