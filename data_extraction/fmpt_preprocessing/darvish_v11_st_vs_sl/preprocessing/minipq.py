"""Minimal pure-Python parquet reader (flat columns, snappy/uncompressed, PLAIN/RLE_DICTIONARY, data page v1/v2)."""
import struct, sys, zlib

# ---------------- thrift compact protocol (generic) ----------------
class R:
    def __init__(s, b, p=0): s.b, s.p = b, p
    def byte(s):
        v = s.b[s.p]; s.p += 1; return v
    def varint(s):
        r = sh = 0
        while True:
            x = s.byte(); r |= (x & 0x7f) << sh; sh += 7
            if not x & 0x80: return r
    def zz(s):
        v = s.varint(); return (v >> 1) ^ -(v & 1)
    def val(s, t):
        if t in (1, 2): return t == 1
        if t == 3: return struct.unpack('b', bytes([s.byte()]))[0]
        if t in (4, 5, 6): return s.zz()
        if t == 7:
            v = struct.unpack('<d', s.b[s.p:s.p+8])[0]; s.p += 8; return v
        if t == 8:
            n = s.varint(); v = s.b[s.p:s.p+n]; s.p += n; return v
        if t in (9, 10):
            h = s.byte(); n = h >> 4; et = h & 15
            if n == 15: n = s.varint()
            return [s.val(et) if et not in (1, 2) else bool(s.byte() == 1) for _ in range(n)]
        if t == 11:
            n = s.varint(); kv = {}
            if n:
                h = s.byte(); kt, vt = h >> 4, h & 15
                for _ in range(n): kv[s.val(kt)] = s.val(vt)
            return kv
        if t == 12: return s.struct()
        raise ValueError(t)
    def struct(s):
        d = {}; fid = 0
        while True:
            h = s.byte()
            if h == 0: return d
            t = h & 15; delta = h >> 4
            fid = fid + delta if delta else s.zz()
            d[fid] = s.val(t)

# ---------------- snappy ----------------
def unsnappy(b):
    r = R(b); n = r.varint(); out = bytearray(); p = r.p
    while p < len(b):
        tag = b[p]; p += 1; t = tag & 3
        if t == 0:
            ln = tag >> 2
            if ln >= 60:
                k = ln - 59; ln = int.from_bytes(b[p:p+k], 'little'); p += k
            ln += 1; out += b[p:p+ln]; p += ln; continue
        if t == 1:
            ln = ((tag >> 2) & 7) + 4; off = ((tag >> 5) << 8) | b[p]; p += 1
        elif t == 2:
            ln = (tag >> 2) + 1; off = int.from_bytes(b[p:p+2], 'little'); p += 2
        else:
            ln = (tag >> 2) + 1; off = int.from_bytes(b[p:p+4], 'little'); p += 4
        st = len(out) - off
        for i in range(ln): out.append(out[st + i])
    assert len(out) == n
    return bytes(out)

def decompress(codec, b):
    if codec == 0: return b
    if codec == 1: return unsnappy(b)
    if codec == 2: return zlib.decompress(b, 31)
    raise ValueError(f"codec {codec}")

# ---------------- encodings ----------------
def rle_hybrid(b, p, bw, count, end):
    out = []
    while len(out) < count and p < end:
        r = R(b, p); h = r.varint(); p = r.p
        if h & 1:
            groups = h >> 1; nb = groups * bw
            bits = int.from_bytes(b[p:p+nb], 'little'); p += nb
            mask = (1 << bw) - 1
            for i in range(groups * 8): out.append((bits >> (i * bw)) & mask)
        else:
            run = h >> 1; w = (bw + 7) // 8
            v = int.from_bytes(b[p:p+w], 'little') if w else 0; p += w
            out.extend([v] * run)
    return out[:count]

def plain(b, ptype, n, p=0):
    out = []
    if ptype == 0:
        bits = int.from_bytes(b[p:p+(n+7)//8], 'little'); return [bool((bits >> i) & 1) for i in range(n)]
    fmt = {1: '<i', 2: '<q', 4: '<f', 5: '<d'}.get(ptype)
    if fmt:
        sz = struct.calcsize(fmt); return [struct.unpack_from(fmt, b, p + i*sz)[0] for i in range(n)]
    if ptype == 6:
        for _ in range(n):
            ln = struct.unpack_from('<i', b, p)[0]; p += 4; out.append(b[p:p+ln]); p += ln
        return out
    if ptype == 3:
        return [b[p+i*12:p+i*12+12] for i in range(n)]
    raise ValueError(ptype)

# ---------------- reader ----------------
def read(path):
    b = open(path, 'rb').read()
    n = struct.unpack('<I', b[-8:-4])[0]
    md = R(b[-8-n:-8]).struct()
    schema = md[2]; nrows = md[3]
    leaves = []  # (name, ptype, converted, logical, repetition)
    for el in schema[1:]:
        if 5 in el and el[5]: raise ValueError("nested schema not supported: " + el[4].decode())
        leaves.append((el[4].decode(), el.get(1), el.get(6), el.get(10), el.get(3, 0)))
    cols = {l[0]: [] for l in leaves}
    for rg in md[4]:
        for ci, cc in enumerate(rg[1]):
            meta = cc[3]; name, ptype, conv, logical, rep = leaves[ci]
            maxdef = 1 if rep == 1 else 0
            codec = meta[4]; nvals = meta[5]
            start = meta.get(11) if meta.get(11) is not None else meta[9]
            if meta.get(11) is not None and meta[11] < meta[9]: start = meta[11]
            p = start; total = meta[7]; endc = start + total
            dic = None; vals = []
            while p < endc and len(vals) < nvals:
                r = R(b, p); ph = r.struct(); p = r.p
                csz = ph[3]; usz = ph[2]; raw = b[p:p+csz]; p += csz
                typ = ph[1]
                if typ == 2:  # dictionary
                    dh = ph[7]; data = decompress(codec, raw); dic = plain(data, ptype, dh[1]); continue
                if typ == 0:  # v1
                    dh = ph[5]; cnt = dh[1]; enc = dh[2]; data = decompress(codec, raw); q = 0
                    if maxdef:
                        ln = struct.unpack_from('<i', data, 0)[0]; defs = rle_hybrid(data, 4, 1, cnt, 4 + ln); q = 4 + ln
                    else:
                        defs = [1] * cnt
                    body = data[q:]
                elif typ == 3:  # v2
                    dh = ph[8]; cnt = dh[1]; enc = dh[4]; dl = dh[5]; rl = dh[6]
                    lv = raw[:rl + dl]; rest = raw[rl + dl:]
                    comp = dh.get(7, True)
                    body = decompress(codec, rest) if comp else rest
                    defs = rle_hybrid(lv, rl, 1, cnt, rl + dl) if maxdef else [1] * cnt
                else:
                    continue
                nn = sum(1 for d in defs if d)
                if enc in (2, 8):
                    bw = body[0]; idx = rle_hybrid(body, 1, bw, nn, len(body)) if bw else [0] * nn; nv = [dic[i] for i in idx]
                elif enc == 0:
                    nv = plain(body, ptype, nn)
                else:
                    raise ValueError(f"{name}: encoding {enc}")
                it = iter(nv)
                vals.extend(next(it) if d else None for d in defs)
            if ptype == 6 and (conv == 0 or (logical and 1 in logical) or True):
                vals = [v.decode('utf-8', 'replace') if isinstance(v, (bytes, bytearray)) else v for v in vals]
            cols[name].extend(vals)
    return cols, nrows

if __name__ == '__main__':
    import pandas as pd
    for f in sys.argv[1:]:
        try:
            c, n = read(f); df = pd.DataFrame(c); print(f, df.shape)
        except Exception as e:
            print(f, 'ERR', repr(e))
