# DIY negative scanner

Scripts for digitising whole rolls of 135 film negatives (colour C-41 or black-and-white) with an
**SVBONY SV205** UVC camera on a DIY stand with backlight and film advance. Instead of the SV205 a phone that
writes RAW (DNG) photos can be used: **Xiaomi 17T** (`--camera xiaomi`); both share the frame detection and the
developing.

The workflow has two steps:

1. **`scan_roll.py`**: photographs every frame of the roll in exactly the same way and stores the raw camera data.
   It uses fixed camera settings and a fixed exposure bracket. With a phone, it imports the RAW photos and checks
   them instead.
2. **`develop_roll.py`**: analyses the scanned roll and writes the positives. It finds the frame position, the film
   base, the film type and the colour balance.

Everything runs locally (v4l2-ctl, numpy, scipy, Pillow, ImageMagick). No images are uploaded anywhere and no cloud
or AI services are used.

## Hardware

- **SVBONY SV205** camera (UVC; 3264×2160 YUYV at 15 fps) with a lens focused on the film plane, **or** a phone held
  fixed above the stand (Xiaomi 17T: 8192×6144 Bayer RAW, used at half resolution).
- **Constant backlight** behind the film, kept at the same brightness for calibration and scanning.
- **Film holder with advance**:
  - the film runs horizontally through the camera view;
  - the perforation is visible at the top and bottom edges of the view (used for scale and the film base level);
  - one frame fits in the view with a few mm to spare on each side;
  - a dark part of the stand next to the film, visible at the left or right edge of the view, is used to measure
    the black and flare level. If there is none, 3 % of the base level is assumed.

The constants that depend on the stand are in `frame_geometry.py`:

- `RIG_PXMM` (71.9 px/mm): image scale, used only when the perforation is not visible. For the phone it is
  `phone.RIG_PXMM` (48.4 px/mm at half resolution); a phone roll stores its own scale from the first frame.
- `FRAME_MM`: camera frame size, used only when no frame of the roll shows all four edges.

## Requirements

- Linux with `v4l2-ctl` (package `v4l-utils`; not needed for the phone)
- Python ≥ 3.8 with `numpy`, `scipy` and `Pillow`
- ImageMagick 7 (the `magick` and `identify` commands)
- Disk space: raw shots take about 0.3 GB per frame (about 11 GB for a 36-exposure roll). They can be deleted
  after developing (`--delete-raw`).

## Usage

### 1. Calibrate the camera (once for a given light)

Put any negative into the holder, keep it still, and run:

```bash
python3 camera.py calibrate
```

This takes a series of 16 exposure times and measures the tone response of each colour channel (Debevec–Malik
method), including the effective exposure-time offset of the camera. The result goes to `camera_calibration.json`.
The file in this repository was made on the author's stand, so recalibrate after changing the lamp, its brightness,
the lens aperture or the camera settings.

The camera is found by name (`SV205`) in `v4l2-ctl --list-devices`; use `--device /dev/videoN` to override.

### 2. Scan a roll

```bash
python3 scan_roll.py ~/scans/roll01 --description "Kodak Gold 200, 2026-12"
```

For every frame the script captures the fixed bracket: 4, 16 and 64 × 100 µs. It takes 8 shots at the shortest time
(half before and half after the longer ones) and 6 shots at each longer time. Then it shows a quick framing check and
counts down 1…10 s while you advance the film to the next frame.

| key | action |
|---|---|
| `q` | quit (the roll can be resumed later with the same command) |
| space / Enter | scan the next frame now |
| `p` | pause / resume the countdown |
| `r` | delete the last saved frame; the next scan replaces it |

After each frame the script prints warnings when:

- the film moved during the series (the series is then repeated automatically, up to 3 times);
- the light brightness changed;
- pixels clip at the shortest time;
- the frame is almost identical to the previous one (film not advanced);
- the frame extends beyond the camera view.

Frame edges that cannot be seen are guessed, e.g. on a dark night shot where the picture border merges with the film
base. The script searches again around the position of the last frames with visible edges: the stand keeps the film
height and angle, so only the horizontal position comes from your advance. It then places any edges it still cannot
find there. The framing line says which edges were guessed.

`ROLL/preview.jpg` always shows the last frame with the frame outline: red when detected, orange when (partly)
guessed.

Options:

| option | meaning |
|---|---|
| `--shots N` | shots at the shortest time (default 8); the longer times get ¾ of that |
| `--countdown S` | seconds for advancing the film (default 10) |
| `--device`, `--calibration` | camera device and calibration file |

### 2b. Or photograph the roll with a phone (Xiaomi 17T)

Take **two RAW photos of every frame**, always with the same manual settings: ISO 50, white balance 3200 K,
1/250 s for colour film or 1/500 s for black-and-white film, the same zoom and focus. Keep the phone fixed so the
frame is at about the same place in every photo. Copy the DNG files to a folder and import them:

```bash
python3 scan_roll.py ~/scans/roll02 --camera xiaomi --source ~/phone/DCIM/roll02 --description "Kodak Gold 200"
```

- The photos are grouped into frames by content: two photos of the same frame are almost identical inside the lit
  window of the stand, so the time between them does not matter.
- They are hard-linked into `ROLL/frame_NNN/` (copied when the folder is on another disk); the originals are not
  changed. Running the command again imports only the new photos, so you can import while you photograph. The
  last frame waits until it has both photos (`--include-incomplete` imports it anyway).
- `--max-frames N` imports at most N frames, e.g. for a test.
- The first photo of the roll sets the working crop (the lit window of the stand with a dark margin) and the lens
  shading map used for the whole roll.
- Warnings: ISO or exposure other than expected or changed within the roll, a frame with a number of photos other
  than 2 (e.g. 4: the film was not advanced), a frame almost identical to the previous one, clipping, and a frame
  out of the view. The framing check and `ROLL/preview.jpg` work as for the SV205.

A roll keeps its camera: `scan_roll.py` refuses to add SV205 frames to a phone roll and vice versa.

### 3. Develop the positives

```bash
python3 develop_roll.py ~/scans/roll01
```

Options:

| option | meaning |
|---|---|
| `--frames 1-5,8` | develop only these frames (roll statistics still use all frames) |
| `--type auto\|colour\|bw` | film type (default: detected) |
| `--rotate 0\|90\|180\|270`, `--mirror` | orientation of the output |
| `--exposure frame\|roll\|D` | `frame`: every frame brought to the same mean density, like a minilab printer (default). `roll`: one exposure for the whole roll. A number: a fixed density shift |
| `--axis roll\|frame\|aR,aB` | grey axis of colour film: shared by the roll (default), per frame, or given |
| `--saturation S`, `--sharpen 1.5` | colour saturation (default 0.85 for the SV205, 1.3 for the phone) and luminance sharpening strength |
| `--margin 0.4` | crop inside the frame edges, in mm |
| `--no-dust` | skip dust and fibre removal |
| `--tiff` | also write 16-bit TIFFs |
| `--output DIR` | output directory (default `ROLL/positives`) |
| `--redo` | recompute the linear negatives from the raw shots |
| `--delete-raw` | delete the raw shots once the linear negative is saved and verified (phone: only the links or copies in the roll) |

The first run builds a linear negative for each frame, which takes about 12 s per frame (SV205) or 2 s (phone).
Later runs reuse it, so trying different options is fast. The camera of the roll is read from `roll.json`.

## Output

```
ROLL/
  roll.json                 roll description, camera settings, bracket
  calibration.json          copy of the calibration used for scanning
  preview.jpg               last framing check
  frame_NNN/
    t004.yuyv t016.yuyv t064.yuyv    raw camera frames (YUYV 4:2:2)
    frame.json              capture log: motion, brightness change, clipping, framing check
    preview.jpg
  linear/
    frame_NNN.tif           linear negative, 16-bit log-encoded RGB (see hdr_merge.py)
    frame_NNN.tif.json      merge log
    frame_NNN.tif.analysis.json, frame_NNN.tif.samples.npy   frame analysis cache
  positives/
    frame_NNN.jpg (+ .json with all parameters, optional .tif)
    contact_sheet.jpg
    roll_result.json        roll statistics: film type, grey axis, light map, frame size
```

## How it works

**Fixed capture.**

- All automatic camera controls are off. Gain, gamma, white balance, saturation and sharpening are fixed (`camera.SETTINGS`).
- Every frame of every roll gets the same exposure bracket, so different rolls are scanned under identical conditions.
- All adaptation to the film happens later, in `develop_roll.py`.

**Calibration** (`camera.py`).

- The camera only outputs processed 8-bit YUYV.
- A Debevec–Malik fit over 16 exposure times gives the response curve of each R′G′B′ channel. It also fits a constant
  exposure-time offset (t_eff = t + δ).
- Perforation holes are excluded: the camera desaturates and mixes channels in direct light.

**Registration and averaging** (`stack.py`).

- Stand vibrations shift the image by a few pixels, and the rolling shutter (rows read over ~66 ms) also bends it.
- For each shot, a dense grid of phase-correlation tile shifts is fitted with a smooth field: a polynomial in y plus
  terms linear in x.
- Shots are warped onto a common reference and averaged. This reduces noise and gives fractional levels beyond 8 bits.

**HDR merge** (`hdr_merge.py`).

- Each series is averaged and linearised with the calibration curves.
- The longer series are registered to the shorter ones and merged as a cascade: a longer series replaces a shorter
  one where the shorter is already dark (channel value < 40) and no channel of the longer one is clipped.
- The brightness ratio between series is measured in the transition zone rather than taken from the nominal times.
- The result is stored as a 16-bit TIFF with logarithmic encoding v = (log2(lin) + 12) · 4096.

**Phone RAW** (`dng.py`, `phone.py`).

- The DNG is read directly: uncompressed 16-bit Bayer data, black and white levels and the lens shading gain maps
  (OpcodeList2) from the file.
- Working image: half resolution (R, mean of both G, B of every 2×2 block; R and B shifted a quarter pixel onto
  the G centre). The Xiaomi 17T lens does not resolve more than that at this distance.
- The phone recomputes the shading map for every photo (a few % apart), while the light on the sensor does not
  change, so the map of the first photo is used for the whole roll.
- The two photos of a frame are registered (tile shifts and a smooth field, as for the SV205) and averaged.

**Frame geometry** (`frame_geometry.py`).

- Frame edges are long straight lines where the bright film base changes to the denser image. Each candidate line is
  scored by the **median** of a wide brightness step along the line, so perforation holes and picture content score
  close to zero.
- Top and bottom edges are found first, with the rotation angle refined by a line fit. Left and right edges are then
  searched perpendicular to them.
- A vertical edge candidate must have the uniform film base of the inter-frame gap on its outer side.
- An edge that cannot be seen is derived from the opposite one and the frame size.
- When an edge is not found, or the frame size or height does not fit the roll, the frame is searched again with
  the expected position from other frames of the roll (`scan_roll.py`: the last frames with visible edges;
  `develop_roll.py`: the whole roll). That search uses the stand's film angle and accepts weaker edges near the
  expected ones. It rejects a single top or bottom edge more than 0.6 mm from the expected film height, and places
  the still missing edges at the expected position. A frame shifted sideways on purpose (e.g. out of the view) is
  still found from its visible edge.
- The scale (px/mm) comes from the perforation pitch (4.75 mm), found by autocorrelation in the rows that repeat
  with a period near the expected pitch (the perforation strips).

**Developing** (`develop_roll.py`).

- *Black/flare level*: measured in the dark strip of the stand.
- *Film base*: sampled in narrow rebate strips above and below the frame and in the gaps between frames, avoiding
  holes.
- *Light map*: the light falloff times the film base is fitted as one log-polynomial for the whole roll. The gaps
  between frames fall in different places on each frame, so together they cover the view. A brightness offset is
  fitted per frame.
- *Film type*: each frame votes. Black-and-white means the R and B grey-axis slopes are within 1 ± 0.15 and the
  chroma is below 0.04 D.
- *Positive*:
  - density relative to the base, then straightening and cropping;
  - dust and fibre removal: thin bright spikes well above the local grain, filled from their surroundings;
  - exposure;
  - luminance sharpening (the camera and lens blur about 30 µm on the film);
  - tone curve: colour film uses a sigmoid on density fitted to lab scans; black-and-white uses a model of a print
    on grade-2 paper.

## Files

| file | purpose |
|---|---|
| `scan_roll.py` | script 1: roll capture |
| `develop_roll.py` | script 2: positives |
| `camera.py` | SV205 access, fixed settings, calibration (`calibrate`), linearisation |
| `hdr_merge.py` | registration, averaging and merge of the exposure bracket; linear TIFF I/O |
| `frame_geometry.py` | frame corners, rotation and scale |
| `stack.py` | registered averaging of camera frames |
| `phone.py` | phone RAW: expected settings, grouping into frames, working crop, merge of the photos of a frame |
| `dng.py` | DNG reader: Bayer data, levels, lens shading maps, half-resolution RGB |
| `crf.py` | Debevec–Malik response-curve solver |
| `yuyv.py` | YUYV frame reading and BT.601 conversion |
| `camera_calibration.json` | calibration from the author's stand (recalibrate for yours) |

## Limitations

- Made for one stand and camera. The constants (camera settings, bracket, scale, colour tone curve) are tuned for it.
- The colour tone curve was fitted to lab scans of Kodak Gold 200. Other films develop correctly but may need
  `--saturation`, `--exposure` or `--axis` adjustments.
- 135 format only (perforation pitch and frame size are built in).
- Linux only: V4L2 and terminal key handling.
- The camera sends chroma at half horizontal resolution (YUYV 4:2:2), so colour detail is lower than luminance detail.
- Phone: only uncompressed Bayer DNG is read. With the Xiaomi 17T at the author's distance the frame is about
  1750×1170 px (48 px/mm); moving the phone closer, so the frame fills more of the sensor, gives more detail.
