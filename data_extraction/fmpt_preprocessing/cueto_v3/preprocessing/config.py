"""
파이프라인 설정 (config)

데이터셋마다 YAML(또는 JSON) 설정 파일 하나를 만들고, 거기에 적지 않은 항목은 아래 DEFAULTS 를 쓴다.
모든 시간 관련 파라미터는 "초" 단위로 적고, 실제 프레임 수는 각 클립의 fps 로 환산한다 (frames()).
그래서 30fps, 60fps, 50fps 등 어떤 프레임률이 들어와도 같은 설정이 같은 의미를 갖는다.

사용:
    from config import load_config
    cfg = load_config("config_gerrit_cole.yaml")
    cfg["stage2"]["conf_thr"]
"""
import copy, json
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent                     # 코드 폴더 (preprocessing/)
ROOT = CODE_DIR.parent if CODE_DIR.name == "preprocessing" else CODE_DIR   # 프로젝트 루트 (data/, docs/ 가 있는 곳)

DEFAULTS = {
    # ------------------------------------------------------------ 데이터셋과 입력 형식
    "dataset": {
        "name": "dataset",                 # 출력 폴더 이름: <output_root>/<name>/
        "output_root": "data/runs",        # 출력 상위 폴더 (시험 실행은 dummy/ 아래로 돌릴 수 있음)
        "raw_dir": "data/raw",             # keypoint 파일 기준 폴더 (manifest 의 file 경로가 이 폴더 기준)
        "manifest": "data/raw/manifest.csv",
        # manifest 열 이름 매핑 (값이 null 이면 그 열이 없다는 뜻)
        "manifest_columns": {
            "video_id": "video_id",        # 필수: 클립(영상) ID
            "pitch_uid": None,             # 투구 ID (한 투구 = 영상 여러 개 가능. 없으면 video_id 로 대신)
            "file": "keypoint_file",       # 필수: keypoint 파일 경로 (raw_dir 기준 상대경로)
            "pitcher_id": None,            # 투수 ID (없으면 default_pitcher_id)
            "throws": None,                # 투구 손 R/L (없으면 throws_regex → default_throws)
            "pitch_type": None,            # 구종
            "game_id": None,               # 경기 ID (예: game_pk). 없으면 date 열(date_proxy), 그것도 없으면 전체 1경기
            "date": None,
            "season": None,
            "fps": None,                   # 원본 fps (없으면 timestamps 로 계산)
            "image_width": None,
            "image_height": None,
        },
        "default_pitcher_id": "pitcher",
        "default_throws": "R",
        "throws_regex": r"\((R|L)\)",      # pitcher_id 문자열에서 투구 손을 뽑는 정규식 (예: "Cole, Gerrit(R)")
        "image_height_default": 720,       # manifest 에 이미지 높이가 없을 때
        "image_width_default": 1280,
        # keypoint 파일 형식
        "file_format": "npz",              # npz | csv | json | custom
        "custom_reader": None,             # file_format=custom 일 때 "module:function" (canonical dict 반환)
        "npz_fields": {                    # NPZ 안 배열 이름 (null 이면 없음)
            "keypoints": "keypoints_xy",           # (T, K, 2)
            "scores": "keypoint_scores",           # (T, K)
            "timestamps": "timestamps_sec",        # (T,)
            "frame_indices": "frame_indices",      # (T,)
            "boxes": "pitcher_boxes_xyxy",         # (T, 4) x1 y1 x2 y2
            "scene_cut": "scene_cut_score",        # (T,)
        },
        "csv": {                           # CSV 는 클립 하나 = 파일 하나. wide 또는 long 형식 자동 판별
            "frame_col": "frame", "time_col": "time",
            "wide_pattern": "{name}_{axis}",       # wide: 열 이름 = 관절이름_x / _y / _score
            "long_joint_col": "joint", "long_x_col": "x", "long_y_col": "y", "long_score_col": "score",
            "box_cols": ["box_x1", "box_y1", "box_x2", "box_y2"], "scene_cut_col": "scene_cut",
        },
        "keypoint_format": "coco17",       # coco17 | halpe26 | mediapipe33 | openpose25 | h36m17 | custom
        "joint_index_override": None,      # custom: {"l_shoulder": 5, "r_shoulder": 6, ...} 12관절 index
        "coord_units": "pixel",            # pixel | normalized (0~1 → 이미지 크기를 곱함)
        "y_axis": "down",                  # down (이미지 좌표) | up
        "score_missing_value": 1.0,        # score 가 없는 형식이면 이 값으로 채움 (모두 유효로 간주)
    },
    # ------------------------------------------------------------ 단계 1: 클립 선별
    "stage1": {
        "include_query": None,             # 처리할 manifest 행을 고르는 pandas query (원본 열 기준). 예: "fps > 45". null 이면 전체
        "manifest_exclude": {},            # {열 이름: [제외할 값, ...]} 예: pose_quality_status: [low_throwing_arm_confidence]
        "reference_filter": None,          # 기준 분포를 만들 클립 pandas query (예: "status == 'success'"). null 이면 전체
        "reference_exempt": True,          # 기준 클립은 no_motion 규칙에서 제외
        "conf_thr": 0.3,
        "no_motion_quantile": 0.01,        # 기준 분포의 이 분위수 미만이면 동작 없음
        "view_cy_frac": 40 / 720,          # 같은 경기 중앙값 대비 박스 세로 위치 차이 / 이미지 높이
        "view_logh": 0.25,                 # 박스 높이 log 차이
        "min_game_n": 5,                   # 구도 비교에 필요한 경기당 최소 클립 수
        "tiny_box_frac": 120 / 720,        # 박스 높이 중앙값 / 이미지 높이 하한
        "ankles_low": 0.5,                 # 양 발목 저신뢰 프레임 비율 상한
        "bottom_cut": 0.3,                 # 박스 아래가 화면 끝에 닿은 프레임 비율 상한
        # 분석 세트: 위에서부터 처음 맞는 이름. 쿼리는 표준 열(pitcher_id, throws, pitch_type, game_id, season, fps_native) 기준
        "analysis_sets": [],               # [{"name": "...", "query": "..."}], 하나도 안 맞으면 "other"
    },
    # ------------------------------------------------------------ 단계 2: 프레임 정제
    "stage2": {
        "target_fps": 30.0,                # 모든 클립을 이 fps 로 맞춤 (필수: 단계 5~8 의 고정 길이 배열에 필요)
        "integer_ratio_tol": 0.05,         # 원본/목표 fps 비가 정수 ± 이 값이면 솎아내기, 아니면 선형 보간 재표집
        "conf_thr": 0.3,
        "outlier_torso": 0.3,              # spike 이상치: 앞뒤 프레임과 몸통 길이 × 이 값 넘게 떨어짐
        "jump_frac": 0.5,                  # 박스 중심 이동 > 박스 높이 × 이 값 → 추적 끊김
        "size_ratio": 1.5,
        "size_jump_center_frac": 0.25,
        "cut_thr": 0.3,                    # scene cut score
        "excursion_max_sec": 0.17,
        "post_cut_drop_sec": 0.1,
        "segment_full_dur_sec": 1.5,       # 이보다 짧은 구간은 동작 점수 감점
        "knee_median_sec": 0.23,           # 무릎 높이 이동 중앙값 창 (30fps 에서 7프레임)
        "interp_max_gap_sec": 0.07,        # 이 길이 이하 공백만 선형 보간 (30fps 2프레임)
        "sg_arm_sec": 0.167,               # Savitzky–Golay 창: 팔 (30fps 5프레임)
        "sg_body_sec": 0.15,               # 나머지 (30fps 5프레임)
        "sg_min_window": 5,
    },
    # ------------------------------------------------------------ 단계 4: 이벤트
    "stage4": {
        "min_leg_lift": 0.5,               # torso 단위
        "pkh_start_margin_sec": 0.05,
        "post_pkh_base_sec": 1.2,
        "onset_min_pre_sec": 0.2,
        "onset_frac": 0.1,
        "onset_max_sec": 1.0,
        "br_window_sec": [0.5, 1.3],       # PKH 이후 release 탐색 창
        "fs_min_after_pkh_sec": 0.2,
        "fs_ground_window_sec": 0.3,
        "fs_ground_dist": 0.08,
        "fs_speed_frac": 0.1,
        "fs_fallback_speed_frac": 0.15,
        "stance_sec": 0.25,
        "stance_valid_frac": 0.8,
        "slowmo_total_sec": 2.2,           # onset→release 가 이보다 길면 slow_motion 으로 실패 처리
        "range_k": 4.0,                    # 구간 타당성: 그룹 중앙값 ± k × robust SD
        "range_group_by": ["pitcher_id", "season"],
        "range_min_sd_sec": 1 / 60,        # robust SD 하한 (MAD 가 0 에 가까운 그룹 보호). 예전 결과와 맞추려고 1/60 초
        "release_align_min_sec": 1.2,
        "wrist_check_sec": 0.1,
    },
    # ------------------------------------------------------------ 단계 3: 정규화
    "stage3": {
        "origin_search_frames": 2,         # PKH 골반이 없으면 ±이 프레임 안에서 찾음
        "style_split_sec": 0.4,            # onset→PKH 가 이보다 짧으면 quick
        "L_dev": 0.25,
        "mirror_lefty": True,              # 좌투수는 x 를 뒤집어 우투수와 같은 방향으로 맞춤
        # 경기 단위 affine 카메라 보정 (D01: 이 프로젝트는 S 적용. split-half 검증 기준은 미달 — 결과 해석 시 보정 전 좌표와 비교)
        "affine_method": "S",              # none | S (준비 자세 일반 affine) | SH (가로만) | M (준비 자세+PKH+BR*) | MH
        "affine_group": ["analysis_set", "game_id"],   # 변환 하나를 맞추는 단위. template = analysis_set 별 경기 평균들의 평균
        "affine_min_stance": 5,            # 준비 자세가 있는 투구가 이보다 적은 경기는 보정 안 함
        "affine_min_style": 3,             # quick/slow 무리 평균을 따로 만들 최소 투구 수
        "affine_scale_range": [0.6, 1.6],  # 변환의 특이값이 이 범위 밖이면 그 경기는 보정 안 함 (단위행렬)
        "affine_max_aniso": 1.6,           # 특이값 비(비등방성) 상한
        "affine_validate": True,           # split-half 검증표(s3_validation.csv) 를 같이 만든다
        "affine_seed": 0,
    },
    # ------------------------------------------------------------ 단계 5: 기준 클립 정렬
    "stage5": {
        "maxstep": 3,
        "ok_tol_sec": 0.17,                # 이벤트 대응 허용 오차 (30fps 5프레임)
        "ok_cost_quantile": 0.99,
    },
    # ------------------------------------------------------------ 단계 6: 품질
    "stage6": {
        "stance_sec": 0.25,
    },
    # ------------------------------------------------------------ 단계 7: DBA
    "stage7": {
        "member_query": None,              # template member 를 고르는 pandas query (s4_events 열 기준). null 이면 전체
        "member_ids_file": None,           # member 를 이 목록 안으로 제한 (CSV, video_id 또는 game_id 열). RQ3 학습 game 전용 template 용
        "min_members": 30,                 # 투수별 member 가 이보다 적으면 그 투수의 전체 ok 클립을 씀
        "max_iter": 20,
        "tol": 1e-3,
        "patience": 2,
        "band": 0.25,
    },
    # ------------------------------------------------------------ 단계 8: feature
    "stage8": {
        "release_window_sec": 1.2,
        "min_width": 0.05,
        "rotation_cross": "neg_to_pos",    # shoulder_dx/hip_dx 부호 바뀜 방향: neg_to_pos | pos_to_neg | any
        "native_events_run": None,
        "orient_center_deg": None,         # 방향각 feature 를 frame 마다 [center−180, center+180) 로 접을 때의 중심 {이름: 도}.
                                           #   null 이면 s8_features.ORIENT_CENTER (Cole·center-field: shoulder 250, hip 275, throw arm 0).
                                           #   카메라·투수가 바뀌면 방향 분포(전체 + 이벤트 frame)에서 가장 빈 방향이 경계가 되도록 다시 정할 것         # native fps 로 단계 1·2·4 만 돌린 보조 run 이름 → *_native duration 열 (C3)
    },
    # ------------------------------------------------------------ RQ3 입력 (rq3_inputs.py)
    "rq3": {
        "cutoffs": ["fs", "br"],           # cutoff 이벤트 (s4 이벤트 이름). 각 cutoff 이전 frame 만 사용
        "sequence_sec": 1.2,               # Q (ordered sequence) 길이: cutoff 이전 이 시간
        "summary_feats": None,             # U·T 요약에 쓸 시계열 feature 이름 목록. null 이면 기본 목록 (rq3_inputs.DEFAULT_SUMMARY)
        "template_ids_file": None,         # prefix DTW template member 제한 (CSV, video_id 또는 game_id). null 이면 단계 7 template(all_data)
    },
}


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path=None):
    """설정 파일(YAML/JSON)을 읽어 DEFAULTS 위에 덮어쓴다.
    상대 경로는 현재 폴더 → 코드 폴더(preprocessing/) → 프로젝트 루트 순서로 찾는다.
    설정 안의 데이터 경로(data/...)는 항상 프로젝트 루트 기준이다 (resolve)."""
    user = {}
    if path:
        p = Path(path)
        if not p.is_absolute():
            p = next((c for c in (Path.cwd() / p, CODE_DIR / p, ROOT / p) if c.exists()), ROOT / p)
        text = p.read_text(encoding="utf-8")
        if p.suffix in (".yaml", ".yml"):
            import yaml
            user = yaml.safe_load(text) or {}
        else:
            user = json.loads(text)
    cfg = deep_merge(DEFAULTS, user)
    cfg["_config_path"] = str(path) if path else None
    if not cfg["stage2"].get("target_fps"):
        raise ValueError("stage2.target_fps 는 필수다 (단계 5~8 이 고정 프레임 간격을 전제로 함)")
    return cfg


def resolve(path):
    """설정 안의 경로 → 절대 경로 (상대 경로는 프로젝트 루트 기준)"""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def frames(sec, fps, minimum=0):
    """초 → 프레임 수 (반올림)"""
    return max(minimum, int(round(sec * fps)))


def odd_window(sec, fps, minimum=5):
    """초 → Savitzky–Golay 용 홀수 창 길이"""
    w = int(round(sec * fps))
    if w % 2 == 0:
        w += 1
    return max(w, minimum)
