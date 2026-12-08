"""
pure-Python: parquet 파일에서 '전부 null 인 문자열 열' 하나만 값으로 채워 새 파일을 쓴다 (2026-11-26, FMPT 전처리).
- 다른 열의 column chunk 바이트는 그대로 복사, 위치(offset)만 다시 계산.
- 대상 열은 PLAIN 인코딩 data page v1 1개 / row group, snappy(literal) 압축으로 새로 씀.
- schema · ARROW:schema · created_by 등 footer 의 다른 내용은 Thrift compact 로 읽은 그대로 다시 씀 (필드 타입 보존).
pyarrow 가 없는 환경용. 결과는 minipq 로 전 열 대조해서 검증한다.
"""
import struct

# ---------------- Thrift compact protocol (타입 보존) ----------------
STOP, TRUE, FALSE, BYTE, I16, I32, I64, DOUBLE, BINARY, LIST, SET, MAP, STRUCT = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12


class Rd:
    def __init__(s, b, p=0): s.b, s.p = b, p
    def byte(s):
        v = s.b[s.p]; s.p += 1; return v
    def varint(s):
        r = sh = 0
        while True:
            x = s.byte(); r |= (x & 0x7F) << sh; sh += 7
            if not x & 0x80: return r
    def zz(s):
        v = s.varint(); return (v >> 1) ^ -(v & 1)
    def val(s, t):
        if t in (TRUE, FALSE): return t == TRUE
        if t == BYTE: return s.byte()
        if t in (I16, I32, I64): return s.zz()
        if t == DOUBLE:
            v = struct.unpack('<d', s.b[s.p:s.p + 8])[0]; s.p += 8; return v
        if t == BINARY:
            n = s.varint(); v = bytes(s.b[s.p:s.p + n]); s.p += n; return v
        if t in (LIST, SET):
            h = s.byte(); n = h >> 4; et = h & 15
            if n == 15: n = s.varint()
            assert et not in (TRUE, FALSE), 'list<bool> 미지원'
            return ('L', et, [s.val(et) for _ in range(n)])
        if t == STRUCT: return s.struct()
        raise ValueError(f"thrift type {t}")
    def struct(s):
        fields = []; last = 0
        while True:
            h = s.byte()
            if h == 0: return ('S', fields)
            d = h >> 4; t = h & 15
            fid = last + d if d else s.zz()
            last = fid
            if t in (TRUE, FALSE):
                fields.append([fid, BOOL_T, t == TRUE])
            else:
                fields.append([fid, t, s.val(t)])

BOOL_T = 100   # 내부 표시: bool 필드


class Wr:
    def __init__(s): s.o = bytearray()
    def varint(s, v):
        while True:
            x = v & 0x7F; v >>= 7
            if v: s.o.append(x | 0x80)
            else: s.o.append(x); return
    def zz(s, v): s.varint((v << 1) ^ (v >> 63))
    def val(s, t, v):
        if t == BYTE: s.o.append(v)
        elif t in (I16, I32, I64): s.zz(v)
        elif t == DOUBLE: s.o += struct.pack('<d', v)
        elif t == BINARY: s.varint(len(v)); s.o += v
        elif t in (LIST, SET):
            _, et, items = v; n = len(items)
            if n < 15: s.o.append((n << 4) | (et if et != BOOL_T else TRUE))
            else: s.o.append(0xF0 | et); s.varint(n)
            for it in items:
                if et in (TRUE, FALSE, BOOL_T): s.o.append(TRUE if it else FALSE)
                else: s.val(et, it)
        elif t == STRUCT: s.struct(v)
        else: raise ValueError(t)
    def struct(s, st):
        _, fields = st; last = 0
        for fid, t, v in sorted(fields, key=lambda f: f[0]):
            wt = (TRUE if v else FALSE) if t == BOOL_T else t
            d = fid - last
            if 0 < d <= 15: s.o.append((d << 4) | wt)
            else: s.o.append(wt); s.zz(fid)
            last = fid
            if t != BOOL_T: s.val(t, v)
        s.o.append(0)


def get(st, fid):
    for f in st[1]:
        if f[0] == fid: return f[2]
    return None

def setf(st, fid, t, v):
    for f in st[1]:
        if f[0] == fid: f[1], f[2] = t, v; return
    st[1].append([fid, t, v])

def delf(st, fid):
    st[1][:] = [f for f in st[1] if f[0] != fid]


# ---------------- snappy (literal only — 유효한 snappy 스트림) ----------------
def snappy_literal(b):
    w = Wr(); w.varint(len(b)); out = w.o; i = 0
    while i < len(b):
        n = min(65536, len(b) - i); L = n - 1
        if L < 60: out.append(L << 2)
        elif L < 256: out += bytes([60 << 2, L])
        else: out += bytes([61 << 2]) + struct.pack('<H', L)
        out += b[i:i + n]; i += n
    return bytes(out)


# ---------------- 대상 열 page 만들기 ----------------
def string_page(values):
    """values: list[bytes] (null 없음). optional 열 (max def level 1), data page v1, PLAIN."""
    n = len(values)
    w = Wr(); w.varint(n << 1); rle = bytes(w.o) + b'\x01'          # RLE run: n 개 모두 def=1
    body = struct.pack('<I', len(rle)) + rle + b''.join(struct.pack('<I', len(v)) + v for v in values)
    comp = snappy_literal(body)
    ph = ('S', [[1, I32, 0], [2, I32, len(body)], [3, I32, len(comp)],
                [5, STRUCT, ('S', [[1, I32, n], [2, I32, 0], [3, I32, 3], [4, I32, 3]])]])
    hw = Wr(); hw.struct(ph); hdr = bytes(hw.o)
    return hdr + comp, len(hdr) + len(body), sum(len(v) for v in values)


def fill(src, dst, column, values_by_rg):
    b = open(src, 'rb').read()
    assert b[:4] == b'PAR1' and b[-4:] == b'PAR1'
    n = struct.unpack('<I', b[-8:-4])[0]
    meta = Rd(b, len(b) - 8 - n).struct()
    schema = get(meta, 2)[2]
    leaf = [get(s, 4) for s in schema[1:]]
    ci = leaf.index(column.encode())
    se = schema[1 + ci]
    assert get(se, 1) == BINARY_PHYS and get(se, 3) == 1, "대상 열이 optional BYTE_ARRAY 가 아님"
    out = bytearray(b'PAR1')
    rgs = get(meta, 4)[2]
    assert len(rgs) == len(values_by_rg)
    for rg, vals in zip(rgs, values_by_rg):
        cols = get(rg, 1)[2]
        assert get(rg, 3) == len(vals)
        rg_start = len(out); tot_unc = tot_comp = 0
        for k, cc in enumerate(cols):
            md = get(cc, 3)
            start = min(x for x in (get(md, 9), get(md, 11)) if x is not None)
            if k != ci:
                size = get(md, 7); chunk = b[start:start + size]
                shift = len(out) - start
                for fid in (9, 10, 11):
                    v = get(md, fid)
                    if v is not None: setf(md, fid, I64, v + shift)
                out += chunk
                assert all(get(cc, f) is None for f in (4, 5, 6, 7)), 'page index 있음 — 미지원'
                tot_unc += get(md, 6); tot_comp += size
            else:
                assert get(get(md, 12), 3) == len(vals), "대상 열이 전부 null 이 아님"
                page, unc, raw = string_page(vals)
                off = len(out); out += page
                setf(md, 2, LIST, ('L', I32, [0, 3]))
                setf(md, 5, I64, len(vals)); setf(md, 6, I64, unc); setf(md, 7, I64, len(page))
                setf(md, 9, I64, off); delf(md, 11); delf(md, 10)
                setf(md, 12, STRUCT, ('S', [[3, I64, 0], [5, BINARY, max(vals)], [6, BINARY, min(vals)],
                                            [7, BOOL_T, True], [8, BOOL_T, True]]))
                setf(md, 13, LIST, ('L', STRUCT, [('S', [[1, I32, 0], [2, I32, 0], [3, I32, 1]])]))
                if get(md, 16) is not None:
                    setf(md, 16, STRUCT, ('S', [[1, I64, raw], [2, LIST, ('L', I64, [])],
                                                [3, LIST, ('L', I64, [0, len(vals)])]]))
                tot_unc += unc; tot_comp += len(page)
        setf(rg, 2, I64, tot_unc); setf(rg, 5, I64, rg_start); setf(rg, 6, I64, tot_comp)
    w = Wr(); w.struct(meta); f = bytes(w.o)
    out += f + struct.pack('<I', len(f)) + b'PAR1'
    open(dst, 'wb').write(bytes(out))
    return meta

BINARY_PHYS = 6
