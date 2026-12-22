# FastALPR Khmer + Number Plate OCR Scripts

Custom scripts built on top of [FastALPR](https://github.com/ankandrew/fast-alpr) that detect license plates and run **two OCR engines on the same detected plate crop**:

- **KiriOCR** (`kiri-ocr`) — strong on **Khmer script**.
- **cct-xs-v2-global-model** (`fast-plate-ocr`) — strong on **plate numbers / Latin characters**.

The scripts combine the strengths of both engines: Khmer-script characters are taken from KiriOCR, and ASCII letters/digits are taken from the cct model. Raw outputs from both engines are also printed so OCR discrepancies can be inspected.

## Scripts

| Script | Input | Display | OCR engines | Notes |
|---|---|---|---|---|
| `detect-plate-in-video-with-khmer-ocr.py` | Video file | Headless | KiriOCR + cct | v1-style video loop, `FRAME_STEP = 5`, timestamps, first-seen tracking, summary |
| `detect-plate-with-khmer-ocr-from-live-video.py` | Video file | Playback window, boxes + labels | KiriOCR + cct | Supports `--step N`, `--no-display`, `q`/ESC to quit |
| `detect-number-plate-from-camera.py` | Camera device | Smooth playback, boxes + labels | KiriOCR + cct | Background worker keeps playback smooth; default device `/dev/video10` |
| `detect-plate-ocr-kiri-ocr.py` | Image | Console | KiriOCR + cct comparison | Sample image test using `moto-kh.jpg` |
| `detect-and-ocr-simple-plate.py` | Image | Console | default | the default script from fast-alpr |

The sample Khmer plate image is `moto-kh.jpg`.

## Dual OCR approach

For every detected plate crop, the scripts run both engines:

1. **KiriOCR**
   - Converts the crop to grayscale.
   - Upscales it (default `4x`) so characters are large enough for KiriOCR's text detector.
   - Adds white padding (`1.5x` the longer side) to give it a page-like context.
   - Writes the padded crop to a temporary PNG because `kiri_ocr.extract_text` accepts an image path.
   - Runs on CPU.

2. **cct-xs-v2-global-model**
   - Uses `fast-plate-ocr` through FastALPR's `DefaultOCR`.
   - Runs on CPU with `CPUExecutionProvider`.

3. **Combination**
   - Khmer-script characters are extracted from KiriOCR's output.
   - ASCII letters/digits are extracted from the cct output.
   - The combined candidate is used for tracking/reporting.
   - Raw KiriOCR and cct outputs are printed for comparison.

## Requirements

- Python `>= 3.10`
- `fast-alpr` with an ONNX runtime
- `kiri-ocr`
- `pillow` (for rendering Khmer labels on video frames)
- `opencv-python` for playback windows (`cv2.imshow`)

## Installation

```bash
pip install "fast-alpr[onnx]" kiri-ocr pillow
pip install opencv-python
```

Traffic video download from https://www.youtube.com/watch?v=UUWeNSbVwCQ

yt-dlp https://www.youtube.com/watch?v=UUWeNSbVwCQ -o /tmp/traffic.webm

The scripts force CPU inference with `CPUExecutionProvider`. If you prefer GPU inference, install `fast-alpr[onnx-gpu]` and adjust the provider settings in the scripts.

First runs may download detector/OCR models from Hugging Face and cache them locally. CPU inference can be slower than real-time on long videos; use `--step N` to process fewer frames.

## Usage

### Dual-OCR video, headless

```bash
python3 delect-plate-in-video-with-khmer-ocr.py /tmp/traffic.webm
```

Default video path is `/tmp/traffic.webm`. Every 5th frame is processed (`FRAME_STEP = 5`). Each plate is printed the first time it is seen, and a summary is printed at the end.

### Dual-OCR video with playback and boxes

```bash
python3 detect-plate-with-khmer-ocr-from-live-video.py /tmp/traffic.webm
python3 detect-plate-with-khmer-ocr-from-live-video.py /tmp/traffic.webm --step 5
python3 detect-plate-with-khmer-ocr-from-live-video.py /tmp/traffic.webm --no-display
```

- `--step N`: process every Nth frame (`1` processes every frame).
- `--no-display`: run without opening a window.
- Press `q` or ESC in the window to quit.
- Detected plates get a green box and dual-OCR labels drawn on the frame.

### Dual-OCR camera with smooth playback

```bash
python3 detect-number-plate-from-camera.py /dev/video10
```

- Default camera device is `/dev/video10`.
- Detection and OCR run in a background worker, so the display loop keeps reading and showing camera frames smoothly without pausing.
- Boxes are drawn as soon as detection results are available; OCR labels are drawn when OCR finishes for matching detection boxes.
- `--no-display` runs headless.
- Press `q` or ESC to quit.

### Single-OCR image/video scripts

```bash
python3 detect-plate-ocr-kiri-ocr.py
python3 detect-plate-and-ocr-with-live-video.py-v1 /tmp/traffic.webm
python3 detect-plate-and-ocr-with-live-video.py /tmp/traffic.webm
```

## Virtual camera setup on Linux

To feed `/tmp/traffic.webm` into a virtual camera device (`/dev/video10`), run these commands as root (Debian/Ubuntu-style):

```bash
sudo apt update
sudo apt install -y v4l2loopback-dkms v4l2loopback-utils v4l-utils ffmpeg
```

Load the virtual video device:

```bash
sudo modprobe -r v4l2loopback || true
sudo modprobe v4l2loopback video_nr=10 card_label="Traffic feed" exclusive_caps=1
```

Verify the device:

```bash
ls -l /dev/video10
v4l2-ctl --list-devices
```

Allow your normal user to read the device:

```bash
sudo chmod 666 /dev/video10
```

Or add your user to the video group (requires logout/login):

```bash
sudo usermod -aG video username
```

Feed the video into the virtual camera device — run this in a separate terminal and keep it running:

```bash
ffmpeg -re -stream_loop -1 -i /tmp/traffic.webm \
  -vf "scale=640:-2" -vcodec rawvideo -pix_fmt yuv420p \
  -f v4l2 /dev/video10
```

Then run the camera script as your normal user:

```bash
python3 detect-number-plate-from-camera.py /dev/video10
```

Cleanup when done:

```bash
sudo modprobe -r v4l2loopback
```

Optional persistent module config:

```bash
echo 'options v4l2loopback video_nr=10 card_label="Traffic feed" exclusive_caps=1' \
  | sudo tee /etc/modprobe.d/v4l2loopback.conf
```

If your distro is not Debian/Ubuntu, adjust the package names accordingly.

## Output format

Example output from the sample Khmer plate:

```text
[    0.00s] plate 'ភ្នំពេញ1AO2901' (detection 0.87, khmer 'ភ្នំពេញ' 0.44, number '1AO2901' 1.00) - frame 0
    kiri-ocr raw: 'ភ្នំពេញIIAAE-2901PHNOA PENH' (conf 0.44)
    cct raw: '1AO2901' (conf 1.00, region 'Cambodia')
```

The combined plate is `ភ្នំពេញ1AO2901` (Khmer province name from KiriOCR + number from cct). Raw engine outputs are printed so discrepancies such as a misread digit can be spotted.

## Notes and troubleshooting

- **No display window**: install the GUI build of OpenCV (`opencv-python`) or use `--no-display`.
- **Camera device not found**: check that `v4l2loopback` is loaded, `/dev/video10` exists, and the `ffmpeg` feed is running.
- **Khmer labels on frames**: the scripts use PIL with a Khmer-capable font (e.g. `GoNotoCurrent.ttf` or Noto Sans Khmer). If no suitable font is found, labels fall back to OpenCV ASCII rendering.
- **Slow inference**: CPU OCR/detection can be slower than real-time. Use `--step N` for video scripts or switch to GPU providers if needed.
- **Filename note**: `delect-plate-in-video-with-khmer-ocr.py` is the exact filename used for the headless dual-OCR video script.

## Acknowledgements

- [FastALPR](https://github.com/ankandrew/fast-alpr)
- [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr)
- [open-image-models](https://github.com/ankandrew/open-image-models)
- [kiri-ocr](https://github.com/mrrtmob/kiri-ocr)

## License

MIT, inherited from the FastALPR repository.
