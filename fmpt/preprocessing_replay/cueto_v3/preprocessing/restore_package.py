"""
전달받은 조각 파일을 원래 폴더 구조로 되돌리기

대화로 보낼 수 있는 파일이 30MB 이하라서 결과를 나눠 보냈다.
  - *.zip                         : 작은 파일 묶음 (코드, 문서, 표, 그림, clean/ 영상별 파일 등) → 압축 해제
  - <원래 이름>.partNNofMM.npz    : 큰 npz 를 투구(클립) 단위로 나눈 조각 → 하나로 합쳐 원래 npz 로 저장
사용법 (이 파일이 있는 폴더에서):
  python restore_package.py              # _transfer/ 안의 조각을 풀고 합쳐 이 폴더에 원래 구조를 만든다
합친 결과는 원본과 배열 값이 완전히 같다 (만든 쪽에서 검증). 조각 파일(_transfer/)은 지우지 않는다 — 확인 후 직접 지울 것.
필요: Python 3, numpy
"""
import json, re, sys, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np

_CODE = Path(__file__).resolve().parent
HERE = _CODE.parent if _CODE.name == "preprocessing" else _CODE   # 프로젝트 루트 (_transfer/ 가 있는 곳)
PART = re.compile(r"^(?P<base>.+)\.part(?P<i>\d+)of(?P<n>\d+)\.npz$")


def merge(parts, out):
    data = [dict(np.load(p, allow_pickle=False)) for p in parts]
    meta = json.loads(str(data[0]["_split_meta"]))
    res = {}
    for k in meta["const"]:
        res[k] = data[0][k]
    for k in meta["row"] + meta["clip"]:
        res[k] = np.concatenate([d[k] for d in data])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **res)
    n_clip = len(res[meta["clip"][0]]) if meta["clip"] else 0
    if n_clip != meta["n_clips"]:
        raise ValueError(f"{out.name}: 클립 수 {n_clip} != {meta['n_clips']} (조각이 빠졌는지 확인)")


def main(src=None):
    T = Path(src) if src else HERE / "_transfer"
    if not T.exists():
        sys.exit(f"{T} 가 없다")
    zips = sorted(T.rglob("*.zip"))
    for z in zips:
        with zipfile.ZipFile(z) as f:
            f.extractall(HERE)
    print(f"zip {len(zips)}개 압축 해제")
    groups = defaultdict(list)
    for p in T.rglob("*.npz"):
        m = PART.match(p.name)
        if m:
            groups[(p.parent.relative_to(T), m["base"], int(m["n"]))].append((int(m["i"]), p))
    for (rel, base, n), lst in sorted(groups.items()):
        lst.sort()
        if len(lst) != n:
            sys.exit(f"{base}: 조각 {len(lst)}/{n} 개만 있음 → 빠진 조각을 받아야 함")
        out = HERE / rel / f"{base}.npz"
        merge([p for _, p in lst], out)
        print(f"합침: {rel / (base + '.npz')} ({n}조각)")
    print("완료. 원래 구조가 이 폴더에 만들어졌다. docs/delivery_guide.md, docs/results_README.md 참고")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
