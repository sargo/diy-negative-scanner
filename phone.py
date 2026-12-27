"""Phone RAW as the camera of the rig (Xiaomi 17T; other phones that write uncompressed Bayer DNG should work too).

Every film frame is photographed twice with fixed manual settings: ISO 50, white balance 3200 K, 1/250 s for colour
film, 1/500 s for black-and-white film. The phone stays fixed above the rig, so the frame is at about the same place
in every photo. The photos are taken with the camera app; scan_roll.py --camera xiaomi imports them from a folder.

- Grouping: consecutive photos of the same film frame are almost identical inside the lit window of the rig
  (correlation > 0.9; between frames < 0.75 because the film moved). Time gaps alone are not reliable.
- Working image: half resolution (R, mean of both G, B of every 2x2 block; the lens does not resolve more), cropped to
  the lit window of the rig plus a dark margin. The crop is found on the first photo of the roll and used for all
  frames. The lens-shading map of the first photo is applied to all photos: the phone recomputes the map for every
  photo (it differs by a few %), while the light falling on the sensor does not change.
- Merge: the photos of a frame are registered (tile shifts -> smooth shift field) and averaged.
- The white balance only changes metadata of a RAW file, not the data; it is kept fixed for consistent previews.
Everything runs locally; no photo is sent anywhere.
"""
import numpy as np
from scipy import ndimage as ndi
import dng, stack

MODEL = 'Xiaomi 17T'
ISO = 50
EXPOSURES = {'colour': 1 / 250, 'bw': 1 / 500}
SHOTS = 2                    # photos per film frame
RIG_PXMM = 48.4              # half-resolution px/mm with the phone above the rig (perforation); used when not visible
SAME_FRAME = 0.9             # window correlation of two photos of the same film frame
CROP_MARGIN_MM = 3.0         # dark rig around the lit window kept in the working image (black/flare level)
CLIP = 0.98                  # raw level (fraction of white) regarded as clipped


def settings(i):
    return dict(model=i['model'], iso=i['iso'], exposure=i['exposure'], fnumber=i['fnumber'], focal=i['focal'])


def film_of(exposure):
    """Film type expected for the exposure time ('colour' / 'bw') or None."""
    for k, t in EXPOSURES.items():
        if exposure and abs(exposure / t - 1) < 0.05:
            return k
    return None


def check_settings(i, ref=None):
    """Warnings about the photo settings: fixed ISO and exposure, the same for the whole roll (ref: first photo)."""
    w = []
    if i['iso'] != ISO:
        w.append(f'ISO {i["iso"]} (expected {ISO})')
    if film_of(i['exposure']) is None:
        w.append(f'exposure {fmt_time(i["exposure"])} (expected ' + ' or '.join(f'{fmt_time(t)} for {k}' for k, t in
                                                                              EXPOSURES.items()) + ')')
    if ref:
        for k in ('model', 'iso', 'exposure', 'fnumber', 'focal'):
            if ref.get(k) is not None and i.get(k) != ref[k]:
                w.append(f'{k} {i.get(k) if k != "exposure" else fmt_time(i[k])} differs from the roll '
                         f'({ref[k] if k != "exposure" else fmt_time(ref[k])})')
    return w


def fmt_time(t):
    return '?' if not t else (f'1/{1 / t:.0f} s' if t < 1 else f'{t:g} s')


def window_similarity(a, b):
    """Correlation of two log thumbnails inside the area lit in both (the window of the rig)."""
    m = (a > np.log(0.06)) & (b > np.log(0.06))
    if m.sum() < 100:
        return 0.0
    x = a[m] - a[m].mean(); y = b[m] - b[m].mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-12))


def group(thumbs):
    """Consecutive photos of the same film frame -> list of index lists."""
    groups = []
    for k, t in enumerate(thumbs):
        if groups and window_similarity(thumbs[k - 1], t) > SAME_FRAME:
            groups[-1].append(k)
        else:
            groups.append([k])
    return groups


def crop_box(i):
    """Lit window of the rig + dark margin on a photo -> (x0, y0, x1, y1) in half-resolution pixels."""
    a = dng.cfa(i); pat = np.array(i['cfa']).reshape(2, 2); dy, dx = map(int, np.argwhere(pat == 1)[0])
    k = 4; g = a[dy::2 * k, dx::2 * k].astype(np.float32)                       # green, 1/8 of the full resolution
    lit = g > float(np.mean(i['black'])) + 0.1 * (np.percentile(g, 99.5) - float(np.mean(i['black'])))
    lab, n = ndi.label(ndi.binary_opening(lit, iterations=2))
    if n == 0:
        raise RuntimeError('no lit window found in the photo')
    big = 1 + int(np.argmax(ndi.sum(np.ones_like(lab), lab, range(1, n + 1))))
    ys, xs = np.nonzero(lab == big); H2, W2 = i['height'] // 2, i['width'] // 2
    m = CROP_MARGIN_MM * RIG_PXMM
    x0, x1 = max(0, int(xs.min() * k - m)), min(W2, int((xs.max() + 1) * k + m))
    y0, y1 = max(0, int(ys.min() * k - m)), min(H2, int((ys.max() + 1) * k + m))
    return [x0 - x0 % 2, y0 - y0 % 2, x1 - x1 % 2, y1 - y1 % 2]


def clipped(i, crop):
    """Fraction of clipped green sites inside the crop (perforation holes are normally clipped)."""
    a = dng.cfa(i); pat = np.array(i['cfa']).reshape(2, 2); dy, dx = map(int, np.argwhere(pat == 1)[0])
    x0, y0, x1, y1 = crop
    g = a[2 * y0 + dy:2 * y1:4, 2 * x0 + dx:2 * x1:4]
    return float((g >= CLIP * i['white']).mean())


def linear(path, crop, gain_maps):
    """One photo -> working image (linear RGB, half resolution, cropped, lens shading of the roll)."""
    return dng.half_rgb(dng.info(path), crop, gain_maps)


def merge(paths, crop, gain_maps, log=print):
    """Photos of one film frame -> registered mean (linear RGB float32) and info."""
    ims = [linear(p, crop, gain_maps) for p in paths]
    H, W, _ = ims[0].shape
    lg = lambda im: ndi.gaussian_filter(np.log(np.clip(im[..., 1], 1e-3, None)), 1.0)
    ref = lg(ims[0]); valid = (ims[0][..., 1] > 0.02) & (ims[0][..., 1] < 0.95)
    out = ims[0].astype(np.float64); reg = []
    for im in ims[1:]:
        P = stack.tile_shifts(ref, lg(im), T=160, ny=10, nx=14, marg=90, minstd=0.02)
        if len(P):
            P = P[[valid[int(cy - 80):int(cy + 80), int(cx - 80):int(cx + 80)].mean() >= 0.9 for cx, cy in P[:, :2]]]
        if len(P) >= 30:
            qx, qy, r, kk = stack.fit_field(P, H, W)
            im = np.stack(stack.warp_planes([im[..., c] for c in range(3)], qx, qy, order=3), -1)
            reg.append(dict(method='field', tiles=kk, residual_px=round(r, 3), shift_px=[round(float(qx[0]), 2), round(float(qy[0]), 2)]))
        elif len(P) >= 3:
            q0 = np.zeros(stack.DEG_Y + 3); qx = q0.copy(); qy = q0.copy(); qx[0] = np.median(P[:, 2]); qy[0] = np.median(P[:, 3])
            im = np.stack(stack.warp_planes([im[..., c] for c in range(3)], qx, qy, order=3), -1)
            reg.append(dict(method='translation', tiles=len(P), shift_px=[round(float(qx[0]), 2), round(float(qy[0]), 2)]))
        else:
            reg.append(dict(method='none (too few common areas)', tiles=len(P)))
        out += im
    out /= len(ims)
    info = dict(photos=len(ims), registration=reg)
    log(f'  photos: {len(ims)}; registration: ' + ('; '.join(
        f'{r["method"]}' + (f' {r["shift_px"][0]:+.1f},{r["shift_px"][1]:+.1f} px' if 'shift_px' in r else '') for r in reg) or 'single photo'))
    return out.astype(np.float32), info
