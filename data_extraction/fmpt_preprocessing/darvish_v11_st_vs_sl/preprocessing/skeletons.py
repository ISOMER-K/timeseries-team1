"""
Keypoint 형식 정의와 역할(role) 관절 매핑

파이프라인 내부에서는 관절을 해부학적 좌우(left/right)가 아니라 "역할"로 부른다.
  throw_* = 던지는 팔 쪽, glove_* = 글러브 팔 쪽, lead_* = 앞으로 내딛는 다리 쪽, back_* = 뒷다리 쪽
우투수: throw/back = 오른쪽, glove/lead = 왼쪽.  좌투수: 반대.
이렇게 하면 좌투수·우투수 데이터를 같은 코드, 같은 feature 이름으로 처리할 수 있다.

ROLE_JOINTS 순서는 예전 J12 순서(l_shoulder, r_shoulder, ...)와 우투수 기준으로 1:1 대응한다.
즉 우투수라면 role 배열 == 예전 left/right 배열이다.
"""
import numpy as np

ROLE_JOINTS = ["glove_shoulder", "throw_shoulder", "glove_elbow", "throw_elbow", "glove_wrist", "throw_wrist",
               "lead_hip", "back_hip", "lead_knee", "back_knee", "lead_ankle", "back_ankle"]
RJ = {n: i for i, n in enumerate(ROLE_JOINTS)}

# 우투수 기준 role → 해부학 관절 이름. 좌투수는 l_/r_ 를 바꾼다.
_ROLE_TO_ANAT_R = {
    "glove_shoulder": "l_shoulder", "throw_shoulder": "r_shoulder", "glove_elbow": "l_elbow", "throw_elbow": "r_elbow",
    "glove_wrist": "l_wrist", "throw_wrist": "r_wrist", "lead_hip": "l_hip", "back_hip": "r_hip",
    "lead_knee": "l_knee", "back_knee": "r_knee", "lead_ankle": "l_ankle", "back_ankle": "r_ankle",
}
ANAT12 = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
          "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"]

# 형식별 관절 이름 (index 순서). 12관절 index 는 아래 _ANAT_INDEX 에서 이름으로 찾는다.
FORMATS = {
    "coco17": ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
               "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"],
    # Halpe-26: COCO 17 + head, neck, hip, 발 6점 (앞 17개는 COCO 와 같음)
    "halpe26": ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
                "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
                "head", "neck", "hip", "l_big_toe", "r_big_toe", "l_small_toe", "r_small_toe", "l_heel", "r_heel"],
    "mediapipe33": ["nose", "l_eye_inner", "l_eye", "l_eye_outer", "r_eye_inner", "r_eye", "r_eye_outer",
                    "l_ear", "r_ear", "mouth_l", "mouth_r", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
                    "l_wrist", "r_wrist", "l_pinky", "r_pinky", "l_index", "r_index", "l_thumb", "r_thumb",
                    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle", "l_heel", "r_heel",
                    "l_foot_index", "r_foot_index"],
    "openpose25": ["nose", "neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist", "mid_hip",
                   "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "r_eye", "l_eye", "r_ear", "l_ear",
                   "l_big_toe", "l_small_toe", "l_heel", "r_big_toe", "r_small_toe", "r_heel"],
    "h36m17": ["pelvis", "r_hip", "r_knee", "r_ankle", "l_hip", "l_knee", "l_ankle", "spine", "thorax", "neck",
               "head", "l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow", "r_wrist"],
}


def anat_index(fmt, override=None):
    """형식 이름 → 해부학 12관절(ANAT12 순서)의 원본 index 배열. custom 이면 override dict 사용."""
    if fmt == "custom" or override:
        if not override:
            raise ValueError("keypoint_format=custom 이면 joint_index_override 가 필요하다")
        missing = [n for n in ANAT12 if n not in override]
        if missing:
            raise ValueError(f"joint_index_override 에 없는 관절: {missing}")
        return np.array([int(override[n]) for n in ANAT12])
    if fmt not in FORMATS:
        raise ValueError(f"알 수 없는 keypoint_format: {fmt} (가능: {list(FORMATS)} 또는 custom)")
    names = FORMATS[fmt]
    return np.array([names.index(n) for n in ANAT12])


def role_index(throws):
    """투구 손 → ROLE_JOINTS 순서의 ANAT12 index. 예: 좌투수의 throw_shoulder = l_shoulder"""
    t = str(throws).upper()[:1]
    if t not in ("R", "L"):
        raise ValueError(f"throws 는 R 또는 L 이어야 한다: {throws}")
    out = []
    for role in ROLE_JOINTS:
        a = _ROLE_TO_ANAT_R[role]
        if t == "L":
            a = ("r_" + a[2:]) if a.startswith("l_") else ("l_" + a[2:])
        out.append(ANAT12.index(a))
    return np.array(out)


def to_roles(arr_k, fmt, throws, override=None):
    """원본 keypoint 배열 (T, K, ...) → role 순서 12관절 배열 (T, 12, ...)"""
    idx = anat_index(fmt, override)[role_index(throws)]
    return arr_k[:, idx]
