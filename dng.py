"""Reading of uncompressed Bayer DNG files (phone RAW). The files are only read, never modified.

- tags of the raw image IFD (and of the EXIF IFD, if there is one);
- the raw CFA matrix as a memory map;
- lens-shading gain maps (OpcodeList2, GainMap);
- a half-resolution linear RGB image: every 2x2 CFA block gives R, the mean of both G and B, black subtracted,
  white = 1. R and B are moved by a quarter pixel onto the position of G, so the colours are registered.
"""
import struct
import numpy as np
from scipy import ndimage as ndi

_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4, 16: 8}
_FMT = {1: 'B', 3: 'H', 4: 'I', 7: 'B', 9: 'i', 11: 'f', 12: 'd', 13: 'I', 16: 'Q'}
TAGS = dict(subfile=254, width=256, height=257, bps=258, compression=259, photometric=262, make=271, model=272,
            offset=273, orientation=274, spp=277, count=279, subifds=330, cfa_dim=33421, cfa=33422, exposure=33434,
            fnumber=33437, exif=34665, iso=34855, date=36867, focal=37386, black_dim=50713, black=50714,
            white=50717, neutral=50728, active_area=50829, opcodes2=51009)


def _ifd(b, off):
    n = struct.unpack_from('<H', b, off)[0]; t = {}
    for i in range(n):
        tag, typ, cnt, val = struct.unpack_from('<HHI4s', b, off + 2 + 12 * i)
        p = struct.unpack('<I', val)[0] if _SIZE.get(typ, 1) * cnt > 4 else off + 2 + 12 * i + 8
        t[tag] = (typ, cnt, p)
    return t, struct.unpack_from('<I', b, off + 2 + 12 * n)[0]


def _val(b, entry):
    typ, cnt, p = entry
    if typ == 2:
        return bytes(b[p:p + cnt]).split(b'\0')[0].decode('latin1', 'replace')
    if typ == 7:
        return bytes(b[p:p + cnt])
    if typ in (5, 10):
        v = struct.unpack_from('<' + ('I' if typ == 5 else 'i') * 2 * cnt, b, p)
        return [v[i] / v[i + 1] if v[i + 1] else 0.0 for i in range(0, len(v), 2)]
    return list(struct.unpack_from('<' + _FMT[typ] * cnt, b, p))


def _gain_maps(blob):
    """GainMap opcodes (id 9) of an opcode list (big-endian) -> list of dicts."""
    n = struct.unpack_from('>I', blob, 0)[0]; o = 4; out = []
    for _ in range(n):
        oid, _ver, _flags, size = struct.unpack_from('>IIII', blob, o); o += 16; q = blob[o:o + size]; o += size
        if oid != 9:
            continue
        top, left, bottom, right, plane, planes, rp, cp, mv, mh = struct.unpack_from('>10I', q, 0)
        sv, sh, ov, oh = struct.unpack_from('>4d', q, 40); mp = struct.unpack_from('>I', q, 72)[0]
        g = np.array(struct.unpack_from('>%df' % (mv * mh * mp), q, 76), np.float32).reshape(mv, mh, mp)[..., 0]
        out.append(dict(top=top, left=left, bottom=bottom, right=right, row_pitch=rp, col_pitch=cp,
                        spacing=[sv, sh], origin=[ov, oh], gains=g.tolist()))
    return out


def info(path):
    """Tags of the raw (CFA) image as a dict."""
    b = np.memmap(path, dtype=np.uint8, mode='r')
    if bytes(b[:4]) != b'II*\0':
        raise ValueError(f'{path}: not a little-endian TIFF/DNG')
    t0, _ = _ifd(b, struct.unpack_from('<I', b, 4)[0]); t = t0
    if _val(b, t0.get(TAGS['photometric'], (3, 1, 0)))[0] != 32803 and TAGS['subifds'] in t0:   # raw in a SubIFD
        for off in _val(b, t0[TAGS['subifds']]):
            s, _ = _ifd(b, off)
            if TAGS['photometric'] in s and _val(b, s[TAGS['photometric']])[0] == 32803:
                t = {**t0, **s}; break
    if TAGS['exif'] in t0:
        e, _ = _ifd(b, _val(b, t0[TAGS['exif']])[0]); t = {**e, **t}
    g = lambda k: _val(b, t[TAGS[k]]) if TAGS[k] in t else None
    d = dict(path=path, make=g('make'), model=g('model'), width=g('width')[0], height=g('height')[0],
             bps=g('bps')[0], compression=g('compression')[0], offset=g('offset')[0], count=g('count')[0],
             orientation=(g('orientation') or [1])[0], cfa=g('cfa'), cfa_dim=g('cfa_dim') or [2, 2],
             black=g('black') or [0.0], black_dim=g('black_dim') or [1, 1], white=(g('white') or [65535])[0],
             neutral=g('neutral'), exposure=(g('exposure') or [None])[0], fnumber=(g('fnumber') or [None])[0],
             iso=(g('iso') or [None])[0], date=g('date'), focal=(g('focal') or [None])[0])
    d['gain_maps'] = _gain_maps(g('opcodes2')) if TAGS['opcodes2'] in t else []
    if d['compression'] != 1 or d['bps'] != 16 or d['count'] != d['width'] * d['height'] * 2 or d['cfa_dim'] != [2, 2]:
        raise ValueError(f'{path}: only uncompressed 16-bit 2x2 Bayer DNG is supported')
    return d


def cfa(i):
    """Raw matrix as a uint16 memory map (H x W)."""
    return np.memmap(i['path'], dtype='<u2', mode='r', offset=i['offset'], shape=(i['height'], i['width']))


def _gain(m, rows, cols):
    """Bilinear interpolation of a gain map at full-resolution rows x cols (separable grid)."""
    g = np.asarray(m['gains'], np.float32); n_v, n_h = g.shape

    def weights(pos, lo, hi, origin, spacing, n):
        idx = np.clip(((pos - lo) / max(hi - lo, 1) - origin) / spacing, 0, n - 1)
        i0 = np.minimum(np.floor(idx).astype(int), n - 2); return i0, (idx - i0).astype(np.float32)
    i0, fy = weights(rows, m['top'], m['bottom'], m['origin'][0], m['spacing'][0], n_v)
    j0, fx = weights(cols, m['left'], m['right'], m['origin'][1], m['spacing'][1], n_h)
    gr = g[i0] * (1 - fy)[:, None] + g[i0 + 1] * fy[:, None]                 # rows x n_h
    return gr[:, j0] * (1 - fx)[None, :] + gr[:, j0 + 1] * fx[None, :]


def half_rgb(i, crop=None, gain_maps=None):
    """Linear RGB at half resolution (float32, black 0, white 1). crop: (x0, y0, x1, y1) in half-resolution pixels.
    gain_maps: lens-shading maps to apply (e.g. one fixed set for a whole roll); None = none."""
    a = cfa(i); H2, W2 = i['height'] // 2, i['width'] // 2
    x0, y0, x1, y1 = crop or (0, 0, W2, H2)
    pat = np.array(i['cfa']).reshape(2, 2)                                   # 0 = R, 1 = G, 2 = B
    bl = np.array(i['black'], np.float32)
    bl = np.broadcast_to(bl.reshape(i['black_dim']) if bl.size == np.prod(i['black_dim']) else bl.mean(), (2, 2))
    planes = {0: [], 1: [], 2: []}
    for dy in (0, 1):
        for dx in (0, 1):
            p = a[2 * y0 + dy:2 * y1:2, 2 * x0 + dx:2 * x1:2].astype(np.float32)
            p = (p - bl[dy, dx]) / (i['white'] - bl[dy, dx])
            for m in gain_maps or []:
                if m['top'] % 2 == dy and m['left'] % 2 == dx and m['row_pitch'] == m['col_pitch'] == 2:
                    p *= _gain(m, np.arange(2 * y0 + dy, 2 * y1, 2), np.arange(2 * x0 + dx, 2 * x1, 2))
            c = int(pat[dy, dx])
            if c != 1:                                   # R, B: a quarter pixel onto the centre of the 2x2 block
                p = ndi.shift(p, ((dy - 0.5) / 2, (dx - 0.5) / 2), order=3, mode='nearest')
            planes[c].append(p)
    return np.stack([planes[0][0], (planes[1][0] + planes[1][1]) / 2, planes[2][0]], -1)


def thumbnail(i, k=16):
    """Fast log-brightness thumbnail of the green channel (every k-th pixel), for grouping and similarity."""
    a = cfa(i); pat = np.array(i['cfa']).reshape(2, 2); dy, dx = map(int, np.argwhere(pat == 1)[0])
    g = a[dy::k, dx::k].astype(np.float32) - float(np.mean(i['black']))
    return np.log(np.clip(g, 1.0, None) / (i['white'] - float(np.mean(i['black']))))
