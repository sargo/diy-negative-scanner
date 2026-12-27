#!/usr/bin/env python3
"""Script 2: positives from a roll scanned by scan_roll.py. Everything runs locally (numpy/scipy/PIL/ImageMagick),
no frames are sent anywhere.

Script 1 photographs every frame the same way; only here the analysis and adaptation to the film take place:
  1. raw shots -> linear negative -> ROLL/linear/frame_NNN.tif (cache: later runs are fast). SV205: hdr_merge (shot
     registration, averaging, linearisation with the calibration stored in the roll at scan time, merge of the
     three times). Phone: phone.merge (the RAW photos of the frame at half resolution, cropped to the window of the
     rig, lens shading of the roll, registered and averaged);
  2. every frame: black/flare level from the dark strip of the rig at the border of the view, frame position
     (frame_geometry: corners, rotation), film-base samples (narrow rebate strips above and below the frame,
     gaps between frames), direct light in the perforation holes;
  3. whole roll: px/mm and frame size (medians), new edge search for uncertain frames using the roll statistics,
     light map x film base = one log polynomial for the roll (samples from all frames - the gaps between frames
     fall in different places) + a light-brightness correction per frame;
  4. film type (colour / black-and-white) from the film data: slopes of the grey axis, image chroma - a vote of
     the frames; the grey axis of a colour film is shared by the roll (a property of the dyes, not of the scene);
  5. positive: density relative to the base, frame straightening and cropping, dust and fibres, exposure like a
     minilab auto-printer (mean density -> target) or one for the roll, luminance sharpening, tone curve
     (colour: curve fitted earlier to lab scans, B&W: model of a print on grade-2 paper);
  6. contact sheet of the roll.

Usage: develop_roll.py ROLL [--frames 1-5,8] [--type auto|colour|bw] [--rotate 0|90|180|270] [--mirror]
       [--exposure frame|roll|D] [--axis roll|frame|aR,aB] [--saturation 0.85] [--sharpen 1.5]
       [--margin 0.4] [--no-dust] [--tiff] [--output DIR] [--redo] [--delete-raw]
"""
import argparse, json, os, re, subprocess, sys, time
import numpy as np
from scipy import ndimage as ndi
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hdr_merge as hm, frame_geometry as fg, phone

SIGMOID = (7.2, 0.38)          # tone curve fitted earlier to lab scans (Kodak Gold), applied to density
SATURATION = 0.85              # the camera runs with saturation=68 (YUV chroma x2), so colours in density are already
                               # separated more strongly than from a phone RAW; 0.85 = chroma like the lab scan
SATURATION_PHONE = 1.3         # phone RAW: chroma close to the SV205 output of the same Gold 200 frames (to be confirmed)
CAMERAS = dict(sv205=dict(rig_pxmm=fg.RIG_PXMM, saturation=SATURATION),
               xiaomi=dict(rig_pxmm=phone.RIG_PXMM, saturation=SATURATION_PHONE))
SHARPEN = (0.018, 1.5)         # (radius in mm on film, strength): compensates camera+lens blur; luminance only,
                               # in density space
DENSITY_TARGET = 0.30          # mean luminance density at which the SIGMOID curve matched the lab scans
                               # (the lab corrects the density of every frame)
MARGIN_MM = 0.4
DEFAULT_FLARE = 0.03           # black+flare as a fraction of the base when there is no dark rig strip in the view
                               # (on the rig the strip gives 3-5 % of the base)
BW_THRESHOLDS = dict(axis=0.15, chroma=0.04)   # B&W film: slopes of the R, B axis within 1 +- 0.15 and chroma < 0.04 D
BW_WEIGHTS = np.array([0.25, 0.5, 0.25])       # neutral B&W density from the channels (G is the least noisy)
PRINT = dict(R=1.05, mid=0.52, dmin=0.05, dmax=2.10, grey=0.18)   # model of a print on grade-2 paper


def sigmoid(o):
    aS, bS = SIGMOID; f = lambda t: 1 / (1 + np.exp(aS * (bS - t)))
    return (f(o) - f(0)) / (f(1) - f(0))


def print_curve(D, R=PRINT['R'], mid=PRINT['mid']):
    """Negative density -> sRGB 0..1: print on paper with range R (ISO), 18 % grey for density `mid`."""
    dmin, dmax, grey = PRINT['dmin'], PRINT['dmax'], PRINT['grey']
    s1 = 0.04 / (dmax - dmin); s2 = (0.9 * dmax - dmin) / (dmax - dmin)
    s = R / (np.log(s2 / (1 - s2)) - np.log(s1 / (1 - s1)))
    dp = -np.log10(grey); c = mid + s * np.log((dp - dmin) / (dmax - dp))
    Dp = dmin + (dmax - dmin) / (1 + np.exp(-(c - D) / s))
    lin = (10 ** (-Dp) - 10 ** (-dmax)) / (10 ** (-dmin) - 10 ** (-dmax))
    return np.where(lin <= .0031308, 12.92 * lin, 1.055 * np.clip(lin, 0, 1) ** (1 / 2.4) - .055)


def _bw_target():
    """Mean B&W density giving the same mean brightness as DENSITY_TARGET for a colour film."""
    y = float(sigmoid(DENSITY_TARGET)); lo, hi = -0.5, 2.0
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if print_curve(m) < y else (lo, m)
    return (lo + hi) / 2


DENSITY_TARGET_BW = _bw_target()


def parse_range(text, available):
    if not text: return list(available)
    out = set()
    for part in text.split(','):
        a, _, b = part.partition('-'); out |= set(range(int(a), int(b or a) + 1))
    return [k for k in available if k in out]


def poly(x, y, W, H, deg=2):
    X = (x - W / 2) / W; Y = (y - H / 2) / H
    return np.stack([X ** i * Y ** j for i in range(deg + 1) for j in range(deg + 1 - i)], -1)


# ------------------------------------------------------------------ 1. linear negative
def linear(roll, nr, R, cal, redo, delete_raw, log):
    d = os.path.join(roll, f'frame_{nr:03d}'); od = os.path.join(roll, 'linear'); os.makedirs(od, exist_ok=True)
    tif = os.path.join(od, f'frame_{nr:03d}.tif')
    if os.path.exists(tif) and not redo:
        return tif
    info_fr = json.load(open(os.path.join(d, 'frame.json')))
    phone_roll = R.get('camera') == 'xiaomi'
    files = info_fr['files'] if phone_roll else sorted(info_fr['files'], key=lambda p: p['time'])
    paths = [os.path.join(d, p['file']) for p in files]
    if not all(os.path.exists(s) for s in paths):
        raise SystemExit(f'frame {nr:03d}: raw files missing and no {tif}')
    t0 = time.time()
    if phone_roll:
        gains = json.load(open(os.path.join(roll, R['lens_shading']))) if R.get('lens_shading') else None
        lin, info = phone.merge(paths, R['crop'], gains, log=lambda m: None)
    else:
        lin, info = hm.merge(paths, [p['time'] for p in files], cal, log=log)
    hm.save_tif(lin, tif)
    info.update(frame=nr, time_s=round(time.time() - t0, 1))
    json.dump(info, open(tif + '.json', 'w'), indent=1)
    if phone_roll:
        log(f'  frame {nr:03d}: linear negative ({info["time_s"]:.0f} s; {info["photos"]} photos; registration ' +
            ('; '.join(r['method'] + (' %+.1f,%+.1f px' % tuple(r['shift_px']) if 'shift_px' in r else '')
                       for r in info['registration']) or 'none (one photo)') + ')')
    else:
        log(f'  frame {nr:03d}: linear negative ({info["time_s"]:.0f} s; shot noise {info.get("frame_noise_Y_LSB")} LSB; '
            f'share of longer times R,G,B: ' + ' / '.join('%.0f,%.0f,%.0f %%' % tuple(100 * np.array(u)) for u in info['share']) + ')')
    if delete_raw:
        chk = hm.read_tif(tif)
        if chk.shape == lin.shape and np.allclose(chk[::97, ::89], lin[::97, ::89], rtol=1e-3, atol=1e-5):
            for s in set(paths): os.remove(s)
            log(f'  frame {nr:03d}: raw shots deleted' + (' (only the links/copies in the roll)' if phone_roll else ''))
    return tif


# ------------------------------------------------------------------ 2. frame analysis
def black_level(lin):
    """Black+flare: dark columns at the border of the camera view (part of the rig outside the film). Rows 15-85 %
    (near the perforation the strip is brightened by the glow of the holes), 10th percentile of column medians."""
    H, W, _ = lin.shape
    g = lin[int(.15 * H):int(.85 * H), :, 1]; cm = np.median(g, 0); dark = cm < 0.25 * np.median(cm)
    strip = np.zeros(W, bool)
    i = 0
    while i < W and dark[i]: strip[i] = True; i += 1
    j = W - 1
    while j >= 0 and dark[j]: strip[j] = True; j -= 1
    strip_all = strip.copy()
    if strip[:W // 2].any(): strip[max(0, np.where(strip[:W // 2])[0].max() - 7):W // 2] = False
    if strip[W // 2:].any(): strip[W // 2:np.where(strip[W // 2:])[0].min() + W // 2 + 8] = False
    if strip.sum() >= 6:
        return np.percentile(np.median(lin[int(.15 * H):int(.85 * H), strip], 0), 10, axis=0), int(strip_all.sum()), strip_all
    return None, 0, strip_all


def frame_mask(C, pxmm, H, W, grow_mm, s=1):
    """Mask of the frame rectangle (corners C) grown by grow_mm, on a grid downscaled s times."""
    u = (C[1] - C[0]) / np.linalg.norm(C[1] - C[0]); v = (C[3] - C[0]) / np.linalg.norm(C[3] - C[0])
    g = grow_mm * pxmm
    P = [C[0] - g * u - g * v, C[1] + g * u - g * v, C[2] + g * u + g * v, C[3] - g * u + g * v]
    im = Image.new('L', (W // s, H // s), 0)
    ImageDraw.Draw(im).polygon([((p[0] + 0.5) / s - 0.5, (p[1] + 0.5) / s - 0.5) for p in P], fill=1)
    return np.array(im, bool)


def analyse(lin, geo_prior=None, log=print):
    H, W, _ = lin.shape
    e0, n_strip, strip = black_level(lin)
    geo = fg.find(lin, log=log, **(geo_prior or {}))
    C = np.array(geo['corners']); px = geo['pxmm']
    # film-border strips just above/below the frame (base reference level)
    s = 2; l2 = lin[:H // s * s, :W // s * s].reshape(H // s, s, W // s, s, 3).mean((1, 3)); h, w = l2.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]; X = (xx + 0.5) * s - 0.5; Y = (yy + 0.5) * s - 0.5
    yT = C[0, 1] + (C[1, 1] - C[0, 1]) * (X - C[0, 0]) / (C[1, 0] - C[0, 0])
    yB = C[3, 1] + (C[2, 1] - C[3, 1]) * (X - C[3, 0]) / (C[2, 0] - C[3, 0])
    m1, m2 = 0.12 * px, 0.5 * px
    rebate = ((Y > yT - m2) & (Y < yT - m1)) | ((Y > yB + m1) & (Y < yB + m2))
    band = (Y > yT - m1) & (Y < yB + m1)
    frame = frame_mask(C, px, H, W, 0.15, s)[:h, :w]
    in_x = (X > C[:, 0].min()) & (X < C[:, 0].max())
    if e0 is None:
        ref0 = np.median(l2[rebate & in_x], 0) if (rebate & in_x).sum() > 100 else np.percentile(l2.reshape(-1, 3), 95, 0)
        e0 = DEFAULT_FLARE * ref0; e0_src = f'default ({DEFAULT_FLARE:.0%} of base)'
    else:
        e0_src = f'dark rig strip ({n_strip} columns)'
    Lc = np.log(np.clip(l2 - e0, 1e-6, None))
    ref = np.median(Lc[rebate & in_x], 0) if (rebate & in_x).sum() > 100 else np.percentile(Lc.reshape(-1, 3), 90, 0)
    # perforation holes (direct light) and their glow
    hole = (Lc[..., 1] > ref[1] + np.log(1.25)) & ~band
    hole_d = ndi.binary_dilation(hole, iterations=int(0.25 * px / s) + 1)
    strip2 = np.zeros(w, bool); strip2[:] = strip[:w * s].reshape(w, s).any(1)
    strip2 = ndi.binary_dilation(strip2, iterations=int(0.3 * px / s))
    cand = (rebate | (band & ~frame)) & ~hole_d & ~strip2[None, :]
    cand &= np.all(np.abs(Lc - ref) < 0.15, -1)
    cand = ndi.binary_erosion(cand, iterations=1)
    rng = np.random.default_rng(seed_of(lin))
    idx = np.flatnonzero(cand)
    if len(idx) > 20000: idx = np.sort(rng.choice(idx, 20000, replace=False))
    samples = np.column_stack([X.ravel()[idx], Y.ravel()[idx], Lc.reshape(-1, 3)[idx]]).astype(np.float32)
    n_reb = int((cand & rebate).sum()); n_gap = int((cand & ~rebate).sum())
    # base colour relative to the light (holes): a colour film has an orange mask
    hole_e = ndi.binary_erosion(hole, iterations=3)
    if hole_e.sum() > 500:
        lt = np.median(l2[hole_e] - e0, 0); bs = np.exp(ref)
        mask = dict(R_G=float(np.log10((bs[0] / bs[1]) / (lt[0] / lt[1]))), B_G=float(np.log10((bs[2] / bs[1]) / (lt[2] / lt[1]))),
                    base_density=np.round(np.log10(lt / bs), 3).tolist())
    else:
        mask = None
    log(f'  black/flare {np.round(e0, 4).tolist()} ({e0_src}); base samples: rebate {n_reb}, gaps {n_gap}'
        + (f'; base vs. light log(R/G) {mask["R_G"]:+.2f}, log(B/G) {mask["B_G"]:+.2f}' if mask else ''))
    return dict(geo=geo, black=np.asarray(e0).tolist(), black_source=e0_src, base_ln=ref.tolist(), base_mask=mask,
                samples_rebate=n_reb, samples_gaps=n_gap), samples


def seed_of(lin):
    return int(abs(float(lin[::211, ::173, 1].sum())) * 1000) % (2 ** 31)


# ------------------------------------------------------------------ 3. light map of the roll
def fit_light_map(samples, W, H, log):
    """log(base_c(x,y)) = polynomial_c(x,y) (shared) + o_frame_c. samples: {nr: array (n, 5)}."""
    nrs = sorted(samples); P = np.concatenate([samples[k] for k in nrs]); f = np.concatenate([np.full(len(samples[k]), i) for i, k in enumerate(nrs)])
    if len(P) < 2000:
        log(f'  WARNING: too few base samples ({len(P)}) - constant light map')
        deg = 0
    else:
        span_y = np.ptp(P[:, 1]) / H; deg = 2 if span_y > 0.5 else 1
    A = poly(P[:, 0], P[:, 1], W, H, deg) if deg else np.ones((len(P), 1))
    q = np.zeros((3, A.shape[1])); o = np.zeros((3, len(nrs))); res = []
    for c in range(3):
        v = P[:, 2 + c]; m = np.ones(len(v), bool); oc = np.zeros(len(nrs))
        for _ in range(6):
            qc = np.linalg.lstsq(A[m], (v - oc[f])[m], rcond=None)[0]
            r = v - A @ qc
            oc = np.array([np.median(r[(f == i) & m]) if ((f == i) & m).sum() > 50 else 0.0 for i in range(len(nrs))])
            oc -= np.median(oc); e = r - oc[f]; m = np.abs(e) < max(0.01, 2.5 * e[m].std())
        qc = np.linalg.lstsq(A[m], (v - oc[f])[m], rcond=None)[0]
        q[c] = qc; o[c] = oc; res.append(float((v - A @ qc - oc[f])[m].std()))
    grid = poly(np.array([0, W / 2, W, 0, W]), np.array([0, H / 2, 0, H, H]), W, H, deg) if deg else np.ones((5, 1))
    wv = grid @ q[1]; var = float(np.exp(wv.max() - wv.min()) - 1)
    log(f'  light map x base: polynomial deg. {deg}, {len(P)} samples from {len(nrs)} frames; residual R,G,B '
        + ', '.join(f'{100 * r:.1f}%' for r in res) + f'; brightness variation in the view (G) {100 * var:.1f}%; '
        f'light brightness between frames (G) +-{100 * np.std(o[1]):.1f}%')
    return dict(degree=deg, coef=q.tolist(), offsets={str(k): o[:, i].tolist() for i, k in enumerate(nrs)}, residual=res)


def base_at(lmap, nr, x, y, W, H):
    q = np.array(lmap['coef']); o = np.array(lmap['offsets'][str(nr)])
    A = poly(x.ravel(), y.ravel(), W, H, lmap['degree']) if lmap['degree'] else np.ones((x.size, 1))
    return np.stack([np.exp(A @ q[c] + o[c]).reshape(x.shape) for c in range(3)], -1)


# ------------------------------------------------------------------ 4-5. frame density and positive
def density(lin, an, lmap, nr, margin):
    """Density relative to the base on the frame grid (straightening, camera scale, margin inside the edges)."""
    H, W, _ = lin.shape; C = np.array(an['geo']['corners']); px = an['geo']['pxmm']
    wmm = np.hypot(*(C[1] - C[0])) / px; hmm = np.hypot(*(C[3] - C[0])) / px
    Wo = int(round((wmm - 2 * margin) * px)); Ho = int(round((hmm - 2 * margin) * px))
    u = np.linspace(margin / wmm, 1 - margin / wmm, Wo); v = np.linspace(margin / hmm, 1 - margin / hmm, Ho)
    U, V = np.meshgrid(u, v)
    sx = (1 - U) * (1 - V) * C[0, 0] + U * (1 - V) * C[1, 0] + U * V * C[2, 0] + (1 - U) * V * C[3, 0]
    sy = (1 - U) * (1 - V) * C[0, 1] + U * (1 - V) * C[1, 1] + U * V * C[2, 1] + (1 - U) * V * C[3, 1]
    ok = (sx >= 1) & (sx <= W - 2) & (sy >= 1) & (sy <= H - 2)
    frac = ok.mean(1)                                   # part of the frame may lie outside the camera view:
    if frac.max() < 0.2: raise RuntimeError('frame (almost) completely outside the view')
    rows = np.where(frac > 0.9 * frac.max())[0]         # keep the visible part
    cols = np.where(ok[rows].all(0))[0]; rows = np.where(ok[:, cols].all(1))[0]; cols = np.where(ok[rows].all(0))[0]
    cut = [round(100 * (1 - len(cols) / Wo), 1), round(100 * (1 - len(rows) / Ho), 1)]
    sx = sx[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]; sy = sy[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    e0 = np.array(an['black']); B = base_at(lmap, nr, sx, sy, W, H)
    D = np.empty(sx.shape + (3,), np.float32)
    for c in range(3):
        l = ndi.map_coordinates(lin[..., c], [sy, sx], order=3, mode='nearest')
        D[..., c] = -np.log10(np.clip(l - e0[c], 1e-5, None) / B[..., c])
    return D, px, cut


def grey_axis(Dk, n_iter=6):
    """Grey axis D_R = aR*D_G, D_B = aB*D_G (line through the base point). Slopes from the pixels closest to the
    current axis (40 % at every density level), only D_G 0.3..1.3 - without the toe and the darkest content."""
    s = np.stack([ndi.uniform_filter(Dk[..., c], 9) for c in range(3)], -1)[::6, ::6].reshape(-1, 3)
    s = s[(s[:, 1] > 0.3) & (s[:, 1] < 1.3)]; a = np.ones(3)
    for _ in range(n_iter):
        ch = np.hypot(s[:, 0] / a[0] - s[:, 1], s[:, 2] / a[2] - s[:, 1]); keep = np.zeros(len(s), bool)
        for lo in np.arange(0.3, 1.3, 0.05):
            k = np.where((s[:, 1] >= lo) & (s[:, 1] < lo + 0.05))[0]
            if len(k) >= 100: keep[k[ch[k] <= np.percentile(ch[k], 40)]] = True
        g = s[keep, 1]; a[0] = (s[keep, 0] * g).sum() / (g * g).sum(); a[2] = (s[keep, 2] * g).sum() / (g * g).sum()
    return float(a[0]), float(a[2])


def features(D):
    """Grey axis of this frame, image chroma off the axis, density range - for film-type detection and exposure."""
    s = np.stack([ndi.uniform_filter(D[..., c], 9) for c in range(3)], -1)[::6, ::6].reshape(-1, 3)
    rng = (s[:, 1] > 0.3) & (s[:, 1] < 1.3)
    out = dict(axis_pixels=int(rng.sum()), D_range=np.round(np.percentile(s[:, 1], [1, 50, 99]), 3).tolist())
    if rng.sum() < 2000:
        out.update(axis=None, chroma=None); return out
    aR, aB = grey_axis(D)
    t = s[(s[:, 1] > 0.2) & (s[:, 1] < 1.2)]
    dr = t[:, 0] / aR - t[:, 1]; db = t[:, 2] / aB - t[:, 1]
    mad = lambda x: 1.4826 * np.median(np.abs(x - np.median(x)))
    out.update(axis=[float(aR), float(aB)], chroma=float(np.hypot(mad(dr), mad(db))))
    return out


def vote(c):
    if c['axis'] is None: return None
    aR, aB = c['axis']
    return 'bw' if (max(abs(aR - 1), abs(aB - 1)) < BW_THRESHOLDS['axis'] and c['chroma'] < BW_THRESHOLDS['chroma']) else 'colour'


def remove_dust(x, px, log):
    """Dust and fibres on the film: narrow (up to ~0.12 mm) density spikes, bright in the positive, clearly above the
    local texture (threshold 7x the RMS of the surroundings, min. 0.02 D) - in smooth areas (wall, sky) almost all are
    found, in fine patterns only distinct ones. Colour is not a criterion: the camera sends chroma at half resolution
    (YUYV 4:2:2). Replaced by a weighted mean of the surroundings (normalized convolution)."""
    g = x[..., 1]; r = max(5, int(round(0.15 * px)) | 1)
    bg = ndi.median_filter(g, size=r); sp = g - bg
    # local texture/grain: median |sp| in 24 px blocks (fibres do not inflate it), maximum of neighbouring blocks
    b = 24; Hb, Wb = sp.shape[0] // b, sp.shape[1] // b
    med = 1.4826 * np.median(np.abs(sp[:Hb * b, :Wb * b]).reshape(Hb, b, Wb, b).transpose(0, 2, 1, 3).reshape(Hb, Wb, -1), -1)
    med = ndi.maximum_filter(med, 3)
    tex = ndi.zoom(med, (sp.shape[0] / Hb, sp.shape[1] / Wb), order=1, grid_mode=True, mode='nearest')
    seed = sp > np.maximum(0.02, 7 * tex)
    low = sp > np.maximum(0.012, 3.5 * tex)                       # hysteresis: the whole fibre from its distinct parts
    lab, n = ndi.label(low)
    if n == 0: return x, 0.0
    has = np.zeros(n + 1, bool); has[np.unique(lab[seed])] = True; has[0] = False
    m = has[lab]
    # only thin parts (width up to ~0.12 mm); wider spots are image content
    rw = int(np.ceil(0.06 * px)); yy, xx = np.mgrid[-rw:rw + 1, -rw:rw + 1]
    wide = ndi.binary_opening(m, structure=(xx ** 2 + yy ** 2) <= rw * rw)
    m &= ~ndi.binary_dilation(wide, iterations=2)
    lab, n = ndi.label(m, structure=np.ones((3, 3)))
    if n == 0: return x, 0.0
    idx = np.arange(1, n + 1); size = ndi.sum(m, lab, idx)
    # long and straight ones (edges, wires, reflections) stay: fibres and dust are short or curly
    ys, xs = np.nonzero(m); li = lab[ys, xs]
    cnt = np.bincount(li, minlength=n + 1).astype(float); cnt[0] = 1
    mx = np.bincount(li, xs, n + 1) / cnt; my = np.bincount(li, ys, n + 1) / cnt
    sxx = np.bincount(li, xs * xs, n + 1) / cnt - mx ** 2; syy = np.bincount(li, ys * ys, n + 1) / cnt - my ** 2
    sxy = np.bincount(li, xs * ys, n + 1) / cnt - mx * my
    tr = sxx + syy; det = sxx * syy - sxy ** 2; l1 = tr / 2 + np.sqrt(np.maximum(tr ** 2 / 4 - det, 0)); l2 = np.maximum(tr - l1, 0)
    straight = (np.sqrt(l1) > 0.3 * px) & (np.sqrt(l2) < 2.0)
    # bright edges of objects lie on tone boundaries (large background gradient); fibres usually on a uniform background
    edge = np.zeros(n + 1, bool); edge[1:] = ndi.mean(ndi.gaussian_gradient_magnitude(bg, 3), lab, idx) > 0.012
    ok = np.zeros(n + 1, bool); ok[1:] = (size >= 6) & ~straight[1:] & ~edge[1:]
    mm = ndi.binary_dilation(ok[lab], structure=np.ones((3, 3)), iterations=2)
    w = (~mm).astype(np.float64); out = x.copy()
    for c in range(3):
        num = ndi.gaussian_filter(x[..., c] * w, 3); den = ndi.gaussian_filter(w, 3)
        fill = num / np.maximum(den, 1e-6)
        bad = den < 0.05
        if bad.any():                                          # areas wider than the filter
            num2 = ndi.gaussian_filter(x[..., c] * w, 10); den2 = ndi.gaussian_filter(w, 10)
            fill = np.where(bad, num2 / np.maximum(den2, 1e-6), fill)
        out[..., c] = np.where(mm, fill, x[..., c])
    frac = float(mm.mean() * 100)
    log(f'  dust/fibres: {int(ok.sum())} objects, {frac:.2f}% of the area replaced by surroundings '
        f'(skipped as image content: {int(straight[1:].sum())} long straight lines, {int((edge & ~straight)[1:].sum())} at edges)')
    return out, frac


def positive(D, px, ftype, axis, delta, a, log):
    """D: frame density. Returns an image 0..1 (H,W,3), or (H,W) for B&W, and the dust fraction."""
    x = D / np.array([axis[0], 1.0, axis[1]])
    dust = 0.0
    if not a.no_dust: x, dust = remove_dust(x, px, log)
    if ftype == 'colour':
        x = x - delta
        Y = x @ np.array([0.3, 0.6, 0.1]); Cc = x - Y[..., None]
        sig = 0.04 * px; Cc = np.stack([ndi.gaussian_filter(Cc[..., i], sig) for i in range(3)], -1)
        if a.sharpen > 0: Y = Y + a.sharpen * (Y - ndi.gaussian_filter(Y, SHARPEN[0] * px))
        out = sigmoid(Y[..., None] + a.saturation * Cc)
    else:
        g = x @ BW_WEIGHTS - delta
        if a.sharpen > 0: g = g + a.sharpen * (g - ndi.gaussian_filter(g, SHARPEN[0] * px))
        out = print_curve(g)
    return np.clip(out, 0, 1), dust


def mean_density(D, axis, ftype):
    x = D / np.array([axis[0], 1.0, axis[1]]); h, w = x.shape[:2]
    y = x @ (np.array([0.3, 0.6, 0.1]) if ftype == 'colour' else BW_WEIGHTS)
    return float(y[int(.03 * h):int(.97 * h), int(.03 * w):int(.97 * w)].mean())


def mean_from_channels(m, axis, ftype):
    """Mean luminance density from the channel means (linear in D, so equal to mean_density)."""
    w = np.array([0.3, 0.6, 0.1]) if ftype == 'colour' else BW_WEIGHTS
    return float((w * np.asarray(m) / np.array([axis[0], 1.0, axis[1]])).sum())


def save(out, path_jpg, a, tiff):
    if out.ndim == 2:
        im = Image.fromarray((out * 255 + 0.5).astype(np.uint8))           # 2-D uint8 -> mode L
    else:
        im = Image.fromarray((out * 255 + 0.5).astype(np.uint8))
    tr = []
    if a.mirror: tr.append(Image.FLIP_LEFT_RIGHT)
    tr += {0: [], 90: [Image.ROTATE_270], 180: [Image.ROTATE_180], 270: [Image.ROTATE_90]}[a.rotate]
    for t in tr: im = im.transpose(t)
    im.save(path_jpg, quality=95, subsampling=0)
    if tiff:
        o = out
        if a.mirror: o = o[:, ::-1]
        o = np.rot90(o, k={0: 0, 90: -1, 180: 2, 270: 1}[a.rotate])
        v = (np.clip(o, 0, 1) * 65535 + 0.5).astype('<u2'); raw = path_jpg + '.raw'
        np.ascontiguousarray(v).tofile(raw); hh, ww = v.shape[:2]
        subprocess.run(['magick', '-size', f'{ww}x{hh}', '-depth', '16', '-endian', 'LSB',
                        ('gray:' if v.ndim == 2 else 'rgb:') + raw, '-define', 'tiff:compression=zip',
                        os.path.splitext(path_jpg)[0] + '.tif'], check=True)
        os.remove(raw)
    return im


def contact_sheet(paths, path, size=420, cols=6):
    if not paths: return
    thumbs = []
    for nr, p in paths:
        im = Image.open(p).convert('RGB'); im.thumbnail((size, size)); thumbs.append((nr, im))
    rows = (len(thumbs) + cols - 1) // cols; cell = size + 16
    sheet = Image.new('RGB', (cols * cell, rows * (cell + 14)), (24, 24, 24)); dr = ImageDraw.Draw(sheet)
    for i, (nr, im) in enumerate(thumbs):
        x0 = (i % cols) * cell + 8; y0 = (i // cols) * (cell + 14) + 8
        sheet.paste(im, (x0 + (size - im.width) // 2, y0 + (size - im.height) // 2))
        dr.text((x0, y0 + size + 2), f'{nr:03d}', fill=(230, 230, 230))
    sheet.save(path, quality=88)


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('roll')
    p.add_argument('--frames', default=None, help='which frames to develop, e.g. 1-5,8 (roll statistics always use all)')
    p.add_argument('--type', choices=['auto', 'colour', 'bw'], default='auto')
    p.add_argument('--rotate', type=int, choices=[0, 90, 180, 270], default=0, help='clockwise rotation of the result')
    p.add_argument('--mirror', action='store_true', help='mirror image (film with the emulsion towards the camera)')
    p.add_argument('--exposure', default='frame', help="'frame' (auto like a minilab), 'roll' (one for all frames) or a number D")
    p.add_argument('--axis', default='roll', help="grey axis: 'roll', 'frame' or 'aR,aB'")
    p.add_argument('--saturation', type=float, default=None,
                   help=f'colour saturation (default {SATURATION} for sv205, {SATURATION_PHONE} for xiaomi)')
    p.add_argument('--sharpen', type=float, default=SHARPEN[1])
    p.add_argument('--margin', type=float, default=MARGIN_MM, help='crop inside the frame edges [mm]')
    p.add_argument('--no-dust', action='store_true', help='skip dust and fibre removal')
    p.add_argument('--tiff', action='store_true', help='also write a 16-bit TIFF')
    p.add_argument('--output', default=None, help='directory for positives (default ROLL/positives)')
    p.add_argument('--redo', action='store_true', help='recompute linear negatives from the raw shots')
    p.add_argument('--delete-raw', action='store_true', help='delete the raw shots after saving the linear negative '
                   '(SV205 about 0.3 GB/frame; phone: the photos in the roll - hard links keep the originals)')
    a = p.parse_args(); log = print
    R = json.load(open(os.path.join(a.roll, 'roll.json'))); cam = R.get('camera', 'sv205')
    cal = json.load(open(os.path.join(a.roll, 'calibration.json'))) if cam == 'sv205' else None
    if a.saturation is None: a.saturation = CAMERAS[cam]['saturation']
    rig = R.get('rig_pxmm') or CAMERAS[cam]['rig_pxmm']
    nrs = sorted(int(m.group(1)) for d in os.listdir(a.roll) if (m := re.fullmatch(r'frame_(\d{3})', d)))
    if not nrs: sys.exit('no frames in ' + a.roll)
    chosen = parse_range(a.frames, nrs)
    out_dir = a.output or os.path.join(a.roll, 'positives'); os.makedirs(out_dir, exist_ok=True)
    log(f'roll: {R.get("description") or a.roll}; {len(nrs)} frames, {len(chosen)} to develop')
    # 1 + 2
    log('1-2. linear negatives and frame analysis')
    AN, SM, tifs = {}, {}, {}
    for nr in nrs:
        tifs[nr] = linear(a.roll, nr, R, cal, a.redo, a.delete_raw, log)
        pa = tifs[nr] + '.analysis.json'; ps = tifs[nr] + '.samples.npy'
        if os.path.exists(pa) and os.path.getmtime(pa) >= os.path.getmtime(tifs[nr]) and not a.redo:
            AN[nr] = json.load(open(pa)); SM[nr] = np.load(ps); continue
        log(f' frame {nr:03d}:')
        lin = hm.read_tif(tifs[nr])
        AN[nr], SM[nr] = analyse(lin, dict(rig_pxmm=rig), log=log)
        json.dump(AN[nr], open(pa, 'w'), indent=1); np.save(ps, SM[nr])
    H, W = R['resolution'][1], R['resolution'][0]
    # 3. roll: px/mm, frame size, position; new search for uncertain edges
    log('3. roll parameters')
    pxs = [AN[k]['geo']['pxmm'] for k in nrs if AN[k]['geo']['pxmm_source'] == 'perforation']
    pxmm = float(np.median(pxs)) if pxs else rig
    full = [k for k in nrs if all(v == 'detected' for v in AN[k]['geo']['edges'].values())]
    if full:
        size = [float(np.median([AN[k]['geo']['size_mm'][i] for k in full])) for i in (0, 1)]
    else:
        size = list(fg.FRAME_MM)
    src = [k for k in nrs if AN[k]['geo']['edges']['top'] == 'detected' and AN[k]['geo']['edges']['bottom'] == 'detected']
    angle = float(np.median([AN[k]['geo']['angle'] for k in src])) if src else None   # the rig keeps the film angle
    src = src or nrs
    pos_y = [float(np.median([np.mean(np.array(AN[k]['geo']['corners'])[i, 1]) for k in src])) for i in ((0, 1), (2, 3))]
    mid_x = float(np.median([np.array(AN[k]['geo']['corners'])[:, 0].mean() for k in (full or nrs)]))
    log(f'  px/mm {pxmm:.2f} ({"perforation, " + str(len(pxs)) + " frames" if pxs else "rig constant"}); '
        f'frame {size[0]:.2f} x {size[1]:.2f} mm (from {len(full)} frames with 4 edges)')
    for nr in nrs:
        g = AN[nr]['geo']; wm = g['size_mm']
        bad = any(v != 'detected' for v in g['edges'].values()) or abs(wm[0] / size[0] - 1) > 0.012 or abs(wm[1] / size[1] - 1) > 0.012
        if bad:
            log(f' frame {nr:03d}: edges {g["edges"]}, {wm[0]:.2f} x {wm[1]:.2f} mm - searching again with roll statistics')
            lin = hm.read_tif(tifs[nr])
            sx_prev = np.array(g['corners'])[:, 0].mean()
            AN[nr], SM[nr] = analyse(lin, dict(pxmm=pxmm, size_mm=size, tol=0.015, centre_x=sx_prev if
                                               any(v == 'detected' for k_, v in g['edges'].items() if k_ in ('left', 'right')) else mid_x,
                                               pos_y=pos_y, angle=angle, rig_pxmm=rig), log=log)
            AN[nr]['searched_again'] = True
            json.dump(AN[nr], open(tifs[nr] + '.analysis.json', 'w'), indent=1); np.save(tifs[nr] + '.samples.npy', SM[nr])
    lmap = fit_light_map(SM, W, H, log)
    # 4. film type, grey axis, exposure
    log('4. film type and colours')
    FE = {}
    for nr in nrs:
        lin = hm.read_tif(tifs[nr])
        D, px, _ = density(lin, AN[nr], lmap, nr, max(a.margin, 0.4))
        FE[nr] = features(D); FE[nr]['vote'] = vote(FE[nr])
        h_, w_ = D.shape[:2]                                 # mean channel densities (centre of the frame)
        FE[nr]['mean_DRGB'] = D[int(.03 * h_):int(.97 * h_), int(.03 * w_):int(.97 * w_)].reshape(-1, 3).mean(0).tolist()
        FE[nr]['mean_D'] = mean_from_channels(FE[nr]['mean_DRGB'], FE[nr]['axis'] or [1.0, 1.0], FE[nr]['vote'] or 'colour')
        c = FE[nr]
        log(f'  frame {nr:03d}: ' + (f'axis {c["axis"][0]:.3f}/{c["axis"][1]:.3f}, chroma {c["chroma"]:.3f} D -> {c["vote"]}'
                                     if c['axis'] else 'density range too small (empty frame?)') + f', mean density {c["mean_D"]:.2f}')
    votes = [FE[k]['vote'] for k in nrs if FE[k]['vote']]
    ftype = a.type if a.type != 'auto' else ('bw' if votes and votes.count('bw') > len(votes) / 2 else 'colour')
    log(f'  film type: {"black-and-white" if ftype == "bw" else "colour"}'
        + (f' (frame votes: colour {votes.count("colour")}, B&W {votes.count("bw")})' if a.type == 'auto' else ' (forced)'))
    axes = np.array([FE[k]['axis'] for k in nrs if FE[k]['axis'] and FE[k]['vote'] == ftype] or [[1.0, 1.0]])
    roll_axis = [float(np.median(axes[:, 0])), float(np.median(axes[:, 1]))]
    if re.fullmatch(r'[\d.]+,[\d.]+', a.axis): roll_axis = [float(v) for v in a.axis.split(',')]
    log(f'  roll grey axis: D_R = {roll_axis[0]:.3f}·D_G, D_B = {roll_axis[1]:.3f}·D_G (from {len(axes)} frames)')
    target = DENSITY_TARGET if ftype == 'colour' else DENSITY_TARGET_BW
    roll_delta = float(np.median([mean_from_channels(FE[k]['mean_DRGB'], roll_axis, ftype) for k in nrs if FE[k]['axis']] or [target])) - target
    # 5. positives
    log('5. positives')
    for nr in chosen:
        t0 = time.time(); lin = hm.read_tif(tifs[nr])
        D, px, cut = density(lin, AN[nr], lmap, nr, a.margin); del lin
        axis = (FE[nr]['axis'] or roll_axis) if a.axis == 'frame' else roll_axis
        md = mean_density(D, axis, ftype)
        if a.exposure == 'frame': delta = md - target
        elif a.exposure == 'roll': delta = roll_delta
        else: delta = float(a.exposure)
        out, dust = positive(D, px, ftype, axis, delta, a, lambda m: None)
        jpg = os.path.join(out_dir, f'frame_{nr:03d}.jpg'); im = save(out, jpg, a, a.tiff)
        g = AN[nr]['geo']
        json.dump(dict(frame=nr, type=ftype, corners=g['corners'], angle=g['angle'], edges=g['edges'], pxmm=px,
                       black=AN[nr]['black'], black_source=AN[nr]['black_source'], grey_axis=axis, mean_density=md,
                       density_shift=delta, exposure=a.exposure, density_target=target, dust_percent=dust, outside_view_percent=cut,
                       margin_mm=a.margin, saturation=a.saturation if ftype == 'colour' else None, sharpen=a.sharpen,
                       curve=dict(sigmoid=SIGMOID) if ftype == 'colour' else dict(print=PRINT), rotate=a.rotate, mirror=a.mirror,
                       size=list(im.size)), open(jpg + '.json', 'w'), indent=1)
        log(f'  frame {nr:03d}: {im.size[0]}x{im.size[1]}, exposure {delta:+.2f} D ({delta / 0.3:+.1f} EV), dust {dust:.2f}%'
            + (f', outside the view {cut[0]}% width/{cut[1]}% height' if max(cut) > 0 else '') + f' ({time.time() - t0:.0f} s)')
    done = [(k, os.path.join(out_dir, f'frame_{k:03d}.jpg')) for k in nrs if os.path.exists(os.path.join(out_dir, f'frame_{k:03d}.jpg'))]
    contact_sheet(done, os.path.join(out_dir, 'contact_sheet.jpg'))
    json.dump(dict(roll=R.get('description'), type=ftype, votes=dict(colour=votes.count('colour'), bw=votes.count('bw')),
                   roll_grey_axis=roll_axis, pxmm=pxmm, frame_mm=size, position_y=pos_y, light_map=lmap,
                   roll_density_shift=roll_delta, density_target=target, frames={str(k): dict(features=FE[k], analysis=AN[k]) for k in nrs}),
              open(os.path.join(out_dir, 'roll_result.json'), 'w'), indent=1)
    log(f'done: {out_dir} (contact sheet: contact_sheet.jpg)')


if __name__ == '__main__':
    main()
