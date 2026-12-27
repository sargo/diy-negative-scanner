"""Position of a 135 frame in the camera view on the film-advance rig (local, no external services).

Rig assumptions: the film runs horizontally, the perforation (if visible) is at the top and bottom of the camera
view, the frame is almost unrotated (up to ±1°) and shifted mainly left/right.

Method: a log-brightness image (mean of log R, G, B) downscaled 2x and median filtered. A frame edge is a long
straight line along which the transition bright film base -> denser image has the same sign in most columns (rows).
The score of a candidate is the MEDIAN of the derivative along the line: the edges of the perforation holes (about
40 % of the length) and random edges of the picture content give a median close to zero. First the top and bottom
edges (with the rotation angle), then the left and right ones (perpendicular); candidates are paired by a distance
matching the frame size. An invisible edge (outside the view or merged with the base, e.g. an underexposed border
of the picture) is derived from the opposite one and the frame size.

With an expected position (from other frames of the roll: centre_x, pos_y, angle) the search uses the expected
angle and also accepts weaker edges close to the expected ones. A single top or bottom edge that does not agree with
the expected film height is rejected (the rig keeps the height; the horizontal position depends on advancing by hand
and the inter-frame gap test already rejects picture content). Edges that are still not found are placed at the
expected position ('assumed') - the best guess for a dark or thin frame whose borders merge with the film base.
"""
import numpy as np
from scipy import ndimage as ndi

PERF_MM = 4.75
FRAME_MM = (36.3, 24.35)
RIG_PXMM = 71.9                 # SV205 on the rig (perforation pitch 341.4 px): expected scale of the view - the
                                # perforation search covers 0.75-1.35x of it; used when the perforation is not visible
S = 2                           # downscaling of the image used for edge search
Y_TOL_MM = 0.6                  # with an expected position: max. difference of the film height from it


def log_image(lin):
    H, W, _ = lin.shape
    L = np.log10(np.clip(lin[:H - H % S, :W - W % S], 1e-4, None)).mean(-1)
    L = L.reshape(H // S, S, W // S, S).mean((1, 3))
    return ndi.median_filter(L, 3)


def perforation_scale(L, rig_pxmm=RIG_PXMM, off_rows=None, off_cols=None):
    """px/mm from the perforation pitch; None if not visible. Rows with holes: their brightness profile has a strong
    periodic component with a pitch of 0.75-1.35x the expected one (share of the row power in the strongest frequency
    > 0.2; picture rows have < 0.1), outside the middle of the view and outside off-film rows (the glow of the holes
    in the dark rig has the same pitch). Mean profile of these rows -> autocorrelation -> pitch. Only the columns of
    the film (without off-film columns and one pitch next to them) are used."""
    h = L.shape[0]
    lo, hi = int(PERF_MM * 0.75 * rig_pxmm / S), int(np.ceil(PERF_MM * 1.35 * rig_pxmm / S))
    cols = np.flatnonzero(~off_cols) if off_cols is not None and not off_cols.all() else np.arange(L.shape[1])
    x0, x1 = (cols[0] + hi, cols[-1] + 1 - hi) if off_cols is not None and off_cols.any() else (cols[0], cols[-1] + 1)
    if x1 - x0 < 4 * hi:
        return None, np.zeros(h, bool)
    L = L[:, x0:x1]; w = L.shape[1]
    P = L - ndi.uniform_filter1d(L, 2 * hi + 1, axis=1)
    F = np.abs(np.fft.rfft(P * np.hanning(w), axis=1)) ** 2; f = np.fft.rfftfreq(w)
    band = (f > 1 / hi) & (f < 1 / lo)
    strip = F[:, band].max(1) / (F[:, 1:].sum(1) + 1e-12) > 0.2
    strip[int(0.3 * h):int(0.7 * h)] = False
    if off_rows is not None:
        strip &= ~off_rows
    if strip.sum() < 10 or hi >= w // 2:
        return None, strip
    prof = P[strip].mean(0)
    ac = np.correlate(prof, prof, 'full')[len(prof) - 1:]; ac /= ac[0]
    k = lo + int(np.argmax(ac[lo:hi]))
    if ac[k] < 0.3:
        return None, strip
    # more precisely: positions of the maxima of multiples (1..5 periods) - median
    ests = []
    for m in range(1, 6):
        c = m * k; a0, a1 = max(1, c - 6), min(len(ac) - 2, c + 6)
        if a1 <= a0: break
        j = a0 + int(np.argmax(ac[a0:a1]))
        y0, y1, y2 = ac[j - 1:j + 2]; d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
        ests.append((j + d) / m)
    return float(np.median(ests)) * S / PERF_MM, strip


def _median_along(G, pos, angle, axis, span, step=3):
    """Median of G along lines: axis='h' -> y = pos + tan(angle)*(x - xc) for x in span; 'v' -> analogously."""
    h, w = G.shape; t = np.tan(np.radians(angle))
    if axis == 'h':
        xs = np.arange(span[0], span[1], step, dtype=float); xc = (span[0] + span[1]) / 2
        yy = pos[:, None] + t * (xs[None, :] - xc); xx = np.broadcast_to(xs, yy.shape)
    else:
        ys = np.arange(span[0], span[1], step, dtype=float); yc = (span[0] + span[1]) / 2
        xx = pos[:, None] - t * (ys[None, :] - yc); yy = np.broadcast_to(ys, xx.shape)
    v = ndi.map_coordinates(G, [yy.ravel(), xx.ravel()], order=1, mode='nearest').reshape(yy.shape)
    return np.median(v, 1)


def _peaks(p, thr, spacing):
    """Local maxima of a profile above the threshold (sub-pixel)."""
    out = []
    for i in range(1, len(p) - 1):
        if p[i] >= thr and p[i] == p[max(0, i - spacing):i + spacing + 1].max():
            d = 0.5 * (p[i - 1] - p[i + 1]) / (p[i - 1] - 2 * p[i] + p[i + 1] + 1e-12)
            out.append((i + float(np.clip(d, -0.5, 0.5)), float(p[i])))
    return out


def _step(L, axis):
    """Difference of mean brightness on both sides (windows 2..6 px of the downscaled image): positive when further
    (down / right) is brighter. A wider base than the gradient - weak edges (thin image near the frame border)
    stand out better from noise."""
    a = 0 if axis == 'h' else 1
    m = ndi.uniform_filter1d(L, 5, axis=a)
    return np.roll(m, -4, axis=a) - np.roll(m, 4, axis=a)


def off_film(L):
    """Dark strips at the border of the camera view (part of the rig, not film): column and row masks."""
    h, w = L.shape; ref = np.median(L)
    col = np.median(L, 0) < ref - 0.6; row = np.median(L, 1) < ref - 0.6
    mc = np.zeros(w, bool); mr = np.zeros(h, bool)
    for m, out in ((col, mc), (row, mr)):
        n = len(m); i = 0
        while i < n and m[i]: out[i] = True; i += 1
        i = n - 1
        while i >= 0 and m[i]: out[i] = True; i -= 1
    return mc, mr


def _refine(G, pos, angle, axis, span):
    """Edge position from the narrow gradient (median along the line) within +-4 px."""
    p = pos + np.arange(-4, 4.01, 0.5)
    v = _median_along(G, p, angle, axis, span)
    i = int(np.argmax(v))
    if 0 < i < len(v) - 1:
        d = 0.5 * (v[i - 1] - v[i + 1]) / (v[i - 1] - 2 * v[i] + v[i + 1] + 1e-12)
        return float(p[i] + 0.5 * np.clip(d, -1, 1))
    return float(pos)


def _choose(cA, cB, size, lo, hi, expected, tol, agree=0.1, strict=False):
    """Choice of a pair of frame edges (start, end) from candidates [(position, strength)]. size: expected frame size,
    lo..hi: visible range, expected: expected centre (from other frames) or None, agree: tolerance of the agreement
    with it (fraction of size).
    Order of criteria: agreement with the expected centre; a pair of both edges before a single one; visible part
    of the frame; edge strength. strict: a single edge that does not agree with the expected centre is rejected
    (a pair of edges at the frame distance is kept). Without any hypothesis the frame is placed at the expected centre."""
    hyp = []
    for a, sa in cA:
        for b, sb in cB:
            d = (b - a) / size - 1
            if abs(d) < tol: hyp.append((a, b, 'detected', 'detected', (sa + sb) * (1 - 0.5 * abs(d) / tol)))
    hyp += [(a, a + size, 'detected', 'derived', sa) for a, sa in cA]
    hyp += [(b - size, b, 'derived', 'detected', sb) for b, sb in cB]

    def score(hp):
        a, b, sa, sb, s = hp
        vis = max(0.0, min(b, hi) - max(a, lo)) / size
        agrees = expected is None or abs((a + b) / 2 - expected) < agree * size
        return (agrees, sa == sb == 'detected', round(min(vis, 1.0), 1), s)
    hyp = [hp for hp in hyp if max(0.0, min(hp[1], hi) - max(hp[0], lo)) >= 0.5 * size]
    if strict and expected is not None:
        hyp = [hp for hp in hyp if score(hp)[0] or score(hp)[1]]
    if not hyp:
        c = expected if expected is not None else (lo + hi) / 2
        return c - size / 2, c + size / 2, 'assumed', 'assumed'
    a, b, sa, sb, _ = max(hyp, key=score)
    return a, b, sa, sb


def find(lin, pxmm=None, size_mm=FRAME_MM, tol=0.04, centre_x=None, pos_y=None, angle=None, rig_pxmm=RIG_PXMM,
         log=print):
    """Returns a dict: corners (4x2, full resolution, order TL, TR, BR, BL), angle, pxmm, edge confidence
    ('detected' / 'derived' from the opposite edge / 'assumed' at the expected position), candidates.
    centre_x, pos_y (y of the top and bottom edge), angle: expected position from other frames of the roll, full
    resolution; used to resolve ambiguities and to place edges that cannot be seen. rig_pxmm: expected scale of the
    camera (perforation search range, fallback when the perforation is not visible)."""
    H, W, _ = lin.shape
    L = log_image(lin); h, w = L.shape
    mc, mr = off_film(L)
    pp, strip = perforation_scale(L, rig_pxmm, mr, mc)
    px_source = 'perforation' if pp else 'rig constant'
    pxmm = pxmm or pp or rig_pxmm
    wk, hk = size_mm[0] * pxmm / S, size_mm[1] * pxmm / S
    gy = ndi.gaussian_filter(L, 1.0, order=(1, 0)); gx = ndi.gaussian_filter(L, 1.0, order=(0, 1))
    sy = _step(L, 'h'); sx = _step(L, 'v')
    mc_d = ndi.binary_dilation(mc, iterations=8); mr_d = ndi.binary_dilation(mr, iterations=8)
    sx[:, mc_d] = 0; sy[mr_d, :] = 0; gx[:, mc_d] = 0; gy[mr_d, :] = 0
    cols_ok = np.where(~mc)[0]; x_min, x_max = (cols_ok.min(), cols_ok.max()) if len(cols_ok) else (0, w - 1)
    angle_expected = angle

    def weak(prof, thr_lo, cands, centre, win):
        """Candidates with weaker peaks (thr_lo) within +-win of an expected edge, added to the strong ones."""
        extra = [(q + 2, s) for q, s in _peaks(prof, thr_lo, 5) if abs(q + 2 - centre) < win]
        return cands + [c for c in extra if all(abs(c[0] - d[0]) > 2 for d in cands)]
    # --- horizontal edges: middle 50 % of the width, angles -1..1° (or the expected angle)
    xr = (int(0.25 * w), int(0.75 * w)); ys = np.arange(2, h - 2, dtype=float)
    if angle_expected is None:
        best = None
        for angle in np.arange(-1.0, 1.0001, 0.1):
            top = _median_along(-sy, ys, angle, 'h', xr); bot = _median_along(sy, ys, angle, 'h', xr)
            sc = np.sort(np.concatenate([top, bot]))[-1]
            if best is None or sc > best[0]: best = (sc, angle)
        # more precisely around the best angle
        for angle in np.arange(best[1] - 0.1, best[1] + 0.1001, 0.02):
            top = _median_along(-sy, ys, angle, 'h', xr); bot = _median_along(sy, ys, angle, 'h', xr)
            sc = top.max() + bot.max()
            if best is None or len(best) == 2 or sc > best[2]: best = (best[0], angle, sc)
        angle = best[1]
    else:                               # the rig keeps the angle: a dark frame would only give the angle of its content
        angle = float(angle_expected)
    top = _median_along(-sy, ys, angle, 'h', xr); bot = _median_along(sy, ys, angle, 'h', xr)
    noise = 1.4826 * np.median(np.abs(np.concatenate([top, bot]) - np.median(np.concatenate([top, bot]))))
    thr = max(6 * noise, 0.006)
    cT = [(y + 2, s) for y, s in _peaks(top, thr, 5) if y + 2 < 0.45 * h]
    cB = [(y + 2, s) for y, s in _peaks(bot, thr, 5) if y + 2 > 0.55 * h]
    agree_y = 0.1
    if pos_y is not None:               # the rig keeps the film height: weaker edges close to the expected ones
        thr_lo = max(3 * noise, 0.004); win = Y_TOL_MM * pxmm / S; agree_y = win / hk
        cT = weak(top, thr_lo, cT, pos_y[0] / S, win); cB = weak(bot, thr_lo, cB, pos_y[1] / S, win)
    yT, yB, sTop, sBot = _choose(cT, cB, hk, 0, h, None if pos_y is None else (pos_y[0] + pos_y[1]) / 2 / S, tol, agree_y,
                                 strict=pos_y is not None)
    conf = dict(top=sTop, bottom=sBot)
    # angle more precisely: position of the detected horizontal edges in 12 column blocks -> line (robust regression)
    slopes = []; xcH = (xr[0] + xr[1]) / 2
    for y0, G, st in ((yT, -gy, sTop), (yB, gy, sBot)):
        if st != 'detected': continue
        bx, by = [], []
        for c0 in np.linspace(max(x_min, 0.15 * w), min(x_max, 0.85 * w) - 0.06 * w, 12):
            c1 = c0 + 0.06 * w; yc = y0 + np.tan(np.radians(angle)) * ((c0 + c1) / 2 - xcH)
            p = yc + np.arange(-5, 5.01, 0.5); v = _median_along(G, p, 0.0, 'h', (int(c0), int(c1)), step=2)
            i = int(np.argmax(v))
            if 0 < i < len(v) - 1 and v[i] > 0:
                d = 0.5 * (v[i - 1] - v[i + 1]) / (v[i - 1] - 2 * v[i] + v[i + 1] + 1e-12)
                bx.append((c0 + c1) / 2); by.append(p[i] + 0.5 * np.clip(d, -1, 1))
        if len(bx) >= 6:
            bx, by = np.array(bx), np.array(by); k = np.ones(len(bx), bool)
            for _ in range(3):
                q = np.polyfit(bx[k], by[k], 1); e = by - np.polyval(q, bx)
                k = np.abs(e) < max(1.0, 2.5 * np.std(e[k]))
            slopes.append(q[0])
    if slopes:
        angle = float(np.degrees(np.arctan(np.mean(slopes))))
    elif angle_expected is None and 'detected' not in (sTop, sBot):
        angle = 0.0                     # no horizontal edge: the searched angle was only that of the picture content
    # --- vertical edges: perpendicular, rows inside the frame (and inside the view)
    yr = (int(max(yT + 0.08 * hk, 0)), int(min(yB - 0.08 * hk, h)))
    if yr[1] - yr[0] < 0.3 * hk:        # the frame is (almost) out of the view vertically: use the middle of the view
        yr = (int(0.3 * h), int(0.7 * h))
    xs = np.arange(2, w - 2, dtype=float)
    left = _median_along(-sx, xs, angle, 'v', yr); right = _median_along(sx, xs, angle, 'v', yr)
    noise = 1.4826 * np.median(np.abs(np.concatenate([left, right]) - np.median(np.concatenate([left, right]))))
    thr = max(4 * noise, 0.003)        # lower than for horizontal edges: candidates are filtered by the gap test anyway
    cL = [(x + 2, s) for x, s in _peaks(left, thr, 5)]; cR = [(x + 2, s) for x, s in _peaks(right, thr, 5)]
    if centre_x is not None:            # weaker edges close to the expected ones (the film is advanced by hand)
        thr_lo = max(2 * noise, 0.002); win = 2.0 * pxmm / S
        cL = weak(left, thr_lo, cL, (centre_x / S) - wk / 2, win); cR = weak(right, thr_lo, cR, (centre_x / S) + wk / 2, win)
    # base level from the film-border strips above and below the frame -> a vertical edge candidate must have
    # an inter-frame gap (uniform base) on its outer side; picture content drops out, frame edges (also of the
    # neighbouring frames) remain. The level is taken in the same columns as the gap (+-2 mm): the light of the
    # rig is not perfectly uniform (e.g. 10 % across the view with the phone)
    t_ = np.tan(np.radians(angle)); xc_ = (xr[0] + xr[1]) / 2; m_ = 0.12 * pxmm / S; M_ = 0.45 * pxmm / S

    def column(x, y0, y1):              # part of a column inside the image (no wrap-around of negative indices)
        y0, y1 = int(max(y0, 0)), int(min(y1, h))
        return L[y0:y1, x] if y1 > y0 else L[:0, x]
    xb = np.arange(max(int(x_min), 0), min(int(x_max) + 1, w), 4); lev = []
    for x in xb:
        v_ = np.concatenate([column(x, yT + t_ * (x - xc_) - M_, yT + t_ * (x - xc_) - m_),
                             column(x, yB + t_ * (x - xc_) + m_, yB + t_ * (x - xc_) + M_)])
        lev.append(np.median(v_) if v_.size >= 4 else np.nan)
    lev = np.array(lev); okb = np.isfinite(lev)
    Lb = float(np.median(lev[okb])) if okb.sum() > 25 else None

    def base_near(x0, x1):
        m = okb & (xb > x0 - 2 * pxmm / S) & (xb < x1 + 2 * pxmm / S)
        return float(np.median(lev[m])) if m.sum() >= 5 else Lb

    def gap(x, side):
        if Lb is None: return True
        x0, x1 = (x - 0.9 * pxmm / S, x - 0.15 * pxmm / S) if side < 0 else (x + 0.15 * pxmm / S, x + 0.9 * pxmm / S)
        x0, x1 = int(max(x0, 0)), int(min(x1, w))
        if x1 - x0 < 3 or mc[x0:x1].any(): return False
        blk = L[yr[0]:yr[1], x0:x1]
        if blk.size < 20: return False
        d = np.abs(blk - base_near(x0, x1))
        return bool(np.median(d) < 0.03 and np.percentile(d, 80) < 0.06)
    cL = [(x, s_) for x, s_ in cL if gap(x, -1)]; cR = [(x, s_) for x, s_ in cR if gap(x, +1)]
    xL, xR, sL, sR = _choose(cL, cR, wk, x_min, x_max + 1, None if centre_x is None else centre_x / S, tol)
    conf.update(left=sL, right=sR)
    # exact position of the detected edges from the narrow gradient
    if conf['top'] == 'detected': yT = _refine(-gy, yT, angle, 'h', xr)
    if conf['bottom'] == 'detected': yB = _refine(gy, yB, angle, 'h', xr)
    if conf['left'] == 'detected': xL = _refine(-gx, xL, angle, 'v', yr)
    if conf['right'] == 'detected': xR = _refine(gx, xR, angle, 'v', yr)
    if conf['left'] == 'derived': xL = xR - wk
    if conf['right'] == 'derived': xR = xL + wk
    if conf['top'] == 'derived': yT = yB - hk
    if conf['bottom'] == 'derived': yB = yT + hk
    # --- corners: intersections of the lines (full resolution, centre of the downscaled pixel)
    t = np.tan(np.radians(angle)); xcH = (xr[0] + xr[1]) / 2; ycV = (yr[0] + yr[1]) / 2

    def intersect(yh, xv):   # y = yh + t*(x - xcH), x = xv - t*(y - ycV)
        x = (xv - t * (yh - t * xcH - ycV)) / (1 + t * t); y = yh + t * (x - xcH)
        return [(x + 0.5) * S - 0.5, (y + 0.5) * S - 0.5]
    C = np.array([intersect(yT, xL), intersect(yT, xR), intersect(yB, xR), intersect(yB, xL)])
    wmm = np.hypot(*(C[1] - C[0])) / pxmm; hmm = np.hypot(*(C[3] - C[0])) / pxmm
    out = dict(corners=C.tolist(), angle=float(angle), pxmm=float(pxmm), pxmm_source=px_source, edges=conf,
               size_mm=[float(wmm), float(hmm)],
               perforation_rows=[int(np.where(strip)[0].min() * S), int(np.where(strip)[0].max() * S)] if strip.any() else None,
               off_film=dict(columns=int(mc.sum() * S), rows=int(mr.sum() * S), left=int(np.argmin(mc) * S) if not mc.all() else W,
                             right=int(np.argmin(mc[::-1]) * S) if not mc.all() else W),
               candidates=dict(top=[[y * S, s] for y, s in cT], bottom=[[y * S, s] for y, s in cB],
                               left=[[x * S, s] for x, s in cL], right=[[x * S, s] for x, s in cR]))
    log(f'  frame: angle {angle:+.2f}°, {wmm:.2f} x {hmm:.2f} mm, px/mm {pxmm:.2f} ({px_source}); '
        f'edges: ' + ', '.join(f'{k} {v}' for k, v in conf.items()))
    return out
