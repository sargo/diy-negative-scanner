"""Linear negative from series of frames with fixed exposure times (bracket camera.SCAN_TIMES).

Each series: frame registration (vibrations, rolling shutter - stack.py) and mean; series registered to the
shorter one; linearisation with the calibration curves; cascade merge: the longer series replaces the shorter one
where the shorter is already dark (channel value < 40) and the longer is not clipped. The brightness ratio of the
series is measured in the transition zone (nominal (t2+delta)/(t1+delta) when there are too few pixels).

Storage: 16-bit RGB TIFF, logarithmic encoding v = (log2(lin) + 12) * 4096 (lin 2^-12..16, step 0.017 %),
`read_tif` returns lin. lin = 1 corresponds to value 128 of each channel's curve at the shortest time.
"""
import os, subprocess, sys
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yuyv, stack, camera
from camera import WIDTH, HEIGHT

LOG_OFFSET, LOG_SCALE = 12.0, 4096.0


def _ramp(x, a0, a1): return np.clip((x - a0) / (a1 - a0), 0, 1)


def register_series(ref, img, valid, log=print):
    """Shift of the longer-series mean relative to the shorter one (log scale). A shift field when there are enough
    tiles; translation only when few; zero when none (the rig is rigid)."""
    H, W = ref.shape
    P = stack.tile_shifts(ndi.gaussian_filter(ref, 1.0), ndi.gaussian_filter(img, 1.0), T=160, ny=16, nx=8, marg=90, minstd=0.02)
    if len(P):
        P = P[[valid[int(cy - 80):int(cy + 80), int(cx - 80):int(cx + 80)].mean() >= 0.9 for cx, cy in P[:, :2]]]
    n = len(P)
    if n >= 30:
        qx, qy, r, k = stack.fit_field(P, H, W)
        return qx, qy, f'field ({k}/{n} tiles, residual {r:.2f} px)'
    q = np.zeros(stack.DEG_Y + 3)
    if n >= 3:
        qx = q.copy(); qy = q.copy(); qx[0] = np.median(P[:, 2]); qy[0] = np.median(P[:, 3])
        return qx, qy, f'translation ({n} tiles) {qx[0]:+.2f},{qy[0]:+.2f} px'
    return q.copy(), q.copy(), 'not registered (too few common areas)'


def merge(files, times, cal, log=print, workers=8):
    """files: raw YUYV series (increasing times). Returns (lin HxWx3 float32, info)."""
    delta = cal.get('time_offset', 0.0); info = dict(series=[])
    Ys, zs, lins = [], [], []
    for path, t in zip(files, times):
        F = yuyv.frames(path, WIDTH, HEIGHT)
        params, use = stack.params_for(F, log=lambda m: None)
        unregistered = len(use) < max(2, len(F) // 2)
        if unregistered:   # too few areas to register (e.g. a long time: almost everything clipped) - the rig is
            use = [(k, np.zeros(stack.DEG_Y + 3), np.zeros(stack.DEG_Y + 3), 0.0, 999) for k in range(len(F))]   # rigid
        Y, U, V = stack.average(F, use, workers=workers)
        # single-frame noise (difference of two frames in smooth areas)
        y0 = yuyv.planes(F[use[0][0]])[0]; y1 = yuyv.planes(F[use[1][0]])[0] if len(use) > 1 else y0
        del F
        res = [p[3] for p in params if np.isfinite(p[3])]        # inf: frame without texture to register on
        info['series'].append(dict(time=t, frames=len(params), used=len(use),
                                   residual_px=round(float(np.median(res)), 3) if res else None,
                                   max_shift_px=round(float(max(np.hypot(p[1][0], p[2][0]) for p in params)), 2),
                                   unregistered=unregistered))
        if len(Ys) == 0:
            sm = ndi.uniform_filter(np.abs(ndi.laplace(ndi.gaussian_filter(Y, 2))), 15) < 0.3
            d = (y0 - y1)[sm & (Y > 30) & (Y < 200)]
            info['frame_noise_Y_LSB'] = round(float(d.std() / np.sqrt(2)), 3) if d.size > 1000 else None
        else:   # registration to the previous (shorter) series, already moved into the coordinates of the first
            fs = np.log(np.clip(Ys[-1] - 16, 0.5, None)); fl = np.log(np.clip(Y - 16, 0.5, None))
            qx, qy, desc = register_series(fs, fl, (Y < 215) & (Ys[-1] > 22), log)
            Y, U, V = stack.warp_planes([Y, U, V], qx, qy); info['series'][-1]['registration_to_shorter'] = desc
        z = camera.decode(Y, U, V); Ys.append(Y); zs.append(z); lins.append(camera.linearise(z, cal))
    # cascade merge
    lin = lins[0].astype(np.float64); scale = np.ones(3); info['ratios'] = []; info['share'] = []
    for i in range(1, len(lins)):
        zp, zl, lp, ll = zs[i - 1], zs[i], lins[i - 1], lins[i]
        nom = (times[i] + delta) / (times[i - 1] + delta); k = np.empty(3); source = []
        for c in range(3):
            ok = (zp[..., c] > 25) & (zp[..., c] < 45) & (zl[..., c] > 25) & (zl.max(-1) < 222)
            if ok.sum() >= 500:
                k[c] = np.median(ll[..., c][ok] / lp[..., c][ok]); source.append('measured')
            else:
                k[c] = nom; source.append('nominal')
        scale = scale * k
        unclipped = _ramp(-zl.max(-1), -238, -222); sh = []
        for c in range(3):
            w = unclipped * _ramp(zl[..., c], -24, -10) * _ramp(-zp[..., c], -40, -25)
            lin[..., c] = (1 - w) * lin[..., c] + w * ll[..., c] / scale[c]; sh.append(round(float((w > 0.5).mean()), 4))
        info['ratios'].append(dict(times=[times[i - 1], times[i]], nominal=round(nom, 3), RGB=np.round(k, 3).tolist(), source=source))
        info['share'].append(sh)
    return lin.astype(np.float32), info


def save_tif(lin, path):
    v = np.clip((np.log2(np.clip(lin, 2.0 ** -LOG_OFFSET, None)) + LOG_OFFSET) * LOG_SCALE, 0, 65535)
    v = np.where(lin > 0, v, 0).astype('<u2')
    raw = path + '.raw'; v.tofile(raw)
    H, W, _ = lin.shape
    subprocess.run(['magick', '-size', f'{W}x{H}', '-depth', '16', '-endian', 'LSB', f'rgb:{raw}',
                    '-define', 'tiff:compression=zip', '-define', 'tiff:predictor=2', path], check=True)
    os.remove(raw)


def read_tif(path):
    w, h = map(int, subprocess.run(['identify', '-format', '%w %h', path], capture_output=True, text=True, check=True).stdout.split())
    raw = subprocess.run(['magick', path, '-depth', '16', '-endian', 'LSB', 'rgb:-'], capture_output=True, check=True).stdout
    v = np.frombuffer(raw, '<u2').reshape(h, w, 3).astype(np.float32)
    return np.where(v > 0, 2.0 ** (v / LOG_SCALE - LOG_OFFSET), 0).astype(np.float32)
