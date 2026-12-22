"""
Detect license plates in a video with fast-alpr, OCR each detection with two
engines at once, draw boxes around the plates, show the video in a window,
and print the plate texts with timestamps.

Two OCR engines are run on every detected plate crop:
  - kiri-ocr: strong on Khmer script (upscaled + white-padded crop, CPU).
  - fast-plate-ocr cct-xs-v2-global-model: strong on plate numbers/Latin
    characters (CPU).

Usage:
    python3 detect-plate-with-khmer-ocr-from-live-video.py [video_path]
        [--step N] [--no-display]

The video path defaults to /tmp/traffic.webm. Press 'q' or ESC in the video
window to quit. Use --step N to process only every Nth frame (faster, but
boxes appear only on sampled frames), and --no-display to run headless.
"""

import argparse
import math
import os
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from kiri_ocr import OCR
from PIL import Image, ImageDraw, ImageFont

from fast_alpr.alpr import ALPR, BaseOCR, OcrResult
from fast_alpr.base import DetectionResult

DEFAULT_VIDEO = "/tmp/traffic.webm"
WINDOW_NAME = "fast-alpr: license plate detection (Khmer + number OCR)"

# Fonts that can render Khmer script; the first one also covers Latin/digits.
LABEL_FONT_CANDIDATES = (
    "/home/tun/.local/share/fonts/GoNotoCurrent.ttf",
    "/usr/share/fonts/google-noto-vf/NotoSansKhmer[wght].ttf",
    "/usr/share/fonts/google-noto/NotoSansKhmer-Medium.ttf",
)
_FONT_CACHE: dict[int, ImageFont.FreeTypeFont] = {}


class KiriOCR(BaseOCR):
    """
    License plate OCR using kiri-ocr's Khmer/English models, forced to CPU.
    """

    def __init__(
        self,
        upscale: int = 4,
        padding_factor: float = 1.5,
        device: str = "cpu",
        decode_method: str = "accurate",
    ) -> None:
        """
        Init KiriOCR: load the kiri-ocr models once, on CPU.

        Parameters:
            upscale: Factor to enlarge the plate crop before OCR.
            padding_factor: White padding added on every side, as a multiple
                of the (upscaled) crop's longer side.
            device: Compute device for the OCR model ('cpu' or 'cuda').
            decode_method: Recognition decoding ('accurate', 'fast', or 'beam').
        """
        self.upscale = upscale
        self.padding_factor = padding_factor
        self.ocr = OCR(device=device, decode_method=decode_method)

    def predict(self, cropped_plate: np.ndarray) -> OcrResult | None:
        if cropped_plate is None:
            return None
        # Enlarge the small crop so its characters are large enough for the
        # text detector, then pad every side with white to give it the
        # page-like context it expects.
        gray = cv2.cvtColor(cropped_plate, cv2.COLOR_BGR2GRAY)
        if self.upscale != 1:
            gray = cv2.resize(gray, None, fx=self.upscale, fy=self.upscale,
                              interpolation=cv2.INTER_CUBIC)
        padding = int(max(gray.shape) * self.padding_factor)
        gray = cv2.copyMakeBorder(
            gray, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=255
        )
        # kiri-ocr's extract_text only accepts an image path, so write the
        # padded crop to a temp file, OCR it, then remove the file.
        with tempfile.NamedTemporaryFile(
            prefix="plate-", suffix=".png", delete=False
        ) as tmp:
            tmp_path = tmp.name
        try:
            cv2.imwrite(tmp_path, gray)
            _, results = self.ocr.extract_text(tmp_path)
        finally:
            os.unlink(tmp_path)
        if not results:
            return None
        plate_text = "".join(r["text"] for r in results)
        if not plate_text:
            return None
        # Result confidences are already in [0, 1].
        avg_confidence = mean(r["confidence"] for r in results)
        return OcrResult(text=plate_text, confidence=avg_confidence)


@dataclass
class DualPlateResult:
    """One detected plate with both OCR outputs and the combined candidate."""

    detection: DetectionResult
    khmer_ocr: OcrResult | None
    number_ocr: OcrResult | None
    khmer_text: str
    number_text: str
    combined_text: str
    khmer_confidence: float
    number_confidence: float


def build_cct_alpr() -> ALPR:
    """ALPR with the YOLO plate detector and fast-plate-ocr's cct model, CPU-only."""
    return ALPR(
        detector_model="yolo-v9-t-384-license-plate-end2end",
        ocr_model="cct-xs-v2-global-model",
        # Force CPU inference: don't let ONNX Runtime auto-select GPU providers.
        ocr_device="cpu",
        ocr_providers=["CPUExecutionProvider"],
        detector_providers=["CPUExecutionProvider"],
    )


def mean_confidence(conf: float | list[float]) -> float:
    """OCR confidence may be one value or one value per character."""
    if isinstance(conf, list):
        return mean(conf) if conf else 0.0
    return float(conf or 0.0)


def is_khmer_char(ch: str) -> bool:
    """True for characters in the Khmer Unicode script block (U+1780-U+17FF)."""
    return 0x1780 <= ord(ch) <= 0x17FF


def khmer_script_only(text: str) -> str:
    """Keep only Khmer-script characters from an OCR text."""
    return "".join(ch for ch in text if is_khmer_char(ch))


def ascii_alnum_upper(text: str) -> str:
    """Keep only ASCII letters/digits, uppercased, from an OCR text."""
    return "".join(ch for ch in text.upper() if ch.isascii() and ch.isalnum())


def crop_plate(frame: np.ndarray, bounding_box) -> np.ndarray:
    """Crop the detected plate region, clamped to the frame bounds."""
    x1, y1 = max(bounding_box.x1, 0), max(bounding_box.y1, 0)
    x2, y2 = min(bounding_box.x2, frame.shape[1]), min(bounding_box.y2, frame.shape[0])
    return frame[y1:y2, x1:x2]


def process_frame(
    frame: np.ndarray, alpr: ALPR, khmer_ocr: KiriOCR
) -> list[DualPlateResult]:
    """Detect plates and run both OCR engines on each detected crop."""
    dual_results: list[DualPlateResult] = []
    for result in alpr.predict(frame):
        detection = result.detection
        number_res = result.ocr
        crop = crop_plate(frame, detection.bounding_box)
        khmer_res = khmer_ocr.predict(crop)

        khmer_text = khmer_script_only(khmer_res.text) if khmer_res else ""
        number_text = ascii_alnum_upper(number_res.text) if number_res else ""
        combined = khmer_text + number_text
        kh_conf = mean_confidence(khmer_res.confidence) if khmer_res else 0.0
        num_conf = mean_confidence(number_res.confidence) if number_res else 0.0
        dual_results.append(
            DualPlateResult(
                detection=detection,
                khmer_ocr=khmer_res,
                number_ocr=number_res,
                khmer_text=khmer_text,
                number_text=number_text,
                combined_text=combined,
                khmer_confidence=kh_conf,
                number_confidence=num_conf,
            )
        )
    return dual_results


def find_label_font_path() -> str | None:
    """Return the first available Khmer-capable label font path."""
    for candidate in LABEL_FONT_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return None


def get_label_font(size: int) -> ImageFont.FreeTypeFont | None:
    """Load and cache a PIL font for the requested pixel size."""
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    path = find_label_font_path()
    if path is None:
        return None
    try:
        font = ImageFont.truetype(path, size)
    except OSError:
        return None
    _FONT_CACHE[size] = font
    return font


def label_lines(dual: DualPlateResult) -> list[str]:
    """Build the on-frame label lines for one dual-OCR detection."""
    lines: list[str] = []
    if dual.combined_text:
        lines.append(
            f"plate: {dual.combined_text} (det {dual.detection.confidence:.2f})"
        )
    if dual.khmer_text:
        lines.append(
            f"khmer: {dual.khmer_text} ({dual.khmer_confidence:.2f})"
        )
    if dual.number_text:
        region = ""
        if dual.number_ocr is not None and dual.number_ocr.region:
            region = f", {dual.number_ocr.region}"
        lines.append(
            f"number: {dual.number_text} ({dual.number_confidence:.2f}{region})"
        )
    return lines


def draw_dual_predictions(
    frame: np.ndarray, dual_results: list[DualPlateResult]
) -> np.ndarray:
    """Draw a box around every detected plate and dual-OCR labels on the frame."""
    annotated = frame.copy()
    for dual in dual_results:
        bbox = dual.detection.bounding_box
        cv2.rectangle(
            annotated,
            (bbox.x1, bbox.y1),
            (bbox.x2, bbox.y2),
            (36, 255, 12),
            2,
        )

    if not dual_results:
        return annotated

    font_size = max(14, min(32, int(annotated.shape[1] / 40)))
    font = get_label_font(font_size)
    if font is None:
        # Fallback: draw ASCII labels with OpenCV.
        font_scale = min(1.25, max(0.4, annotated.shape[1] / 1000))
        thickness = 1 if font_scale < 0.75 else 2
        outline = thickness + max(3, round(font_scale * 3))
        for dual in dual_results:
            lines = label_lines(dual)
            if not lines:
                continue
            bbox = dual.detection.bounding_box
            _, text_height = cv2.getTextSize(
                lines[0], cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )[0]
            line_gap = max(14, round(text_height * 0.6))
            line_height = text_height + line_gap
            text_y = bbox.y1 - 10 - ((len(lines) - 1) * line_height)
            if text_y - text_height < 0:
                text_y = bbox.y2 + text_height + 10
            for idx, line in enumerate(lines):
                text_width, current_height = cv2.getTextSize(
                    line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
                )[0]
                text_x = min(
                    max(bbox.x1, 5),
                    max(5, annotated.shape[1] - text_width - 5),
                )
                current_y = min(
                    max(text_y + idx * line_height, current_height + 5),
                    annotated.shape[0] - 5,
                )
                cv2.putText(
                    annotated, line, (text_x, current_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0),
                    outline, cv2.LINE_AA,
                )
                cv2.putText(
                    annotated, line, (text_x, current_y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255),
                    thickness, cv2.LINE_AA,
                )
        return annotated

    pil_img = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    for dual in dual_results:
        lines = label_lines(dual)
        if not lines:
            continue
        bbox = dual.detection.bounding_box
        metrics: list[tuple[str, int, int]] = []
        max_width = 0
        total_height = 0
        for line in lines:
            left, top, right, bottom = draw.textbbox((0, 0), line, font=font)
            width = right - left
            height = bottom - top
            metrics.append((line, width, height))
            max_width = max(max_width, width)
            total_height += height + 4

        text_x = min(max(bbox.x1, 5), max(5, pil_img.width - max_width - 5))
        text_y = bbox.y1 - 10 - total_height
        if text_y < 5:
            text_y = bbox.y2 + 10
        text_y = min(
            max(text_y, 5),
            max(5, pil_img.height - total_height - 5),
        )
        draw.rectangle(
            [
                text_x - 4,
                text_y - 4,
                text_x + max_width + 4,
                text_y + total_height + 4,
            ],
            fill=(0, 0, 0),
        )
        current_y = text_y
        for line, _, height in metrics:
            draw.text(
                (text_x, current_y),
                line,
                font=font,
                fill=(255, 255, 255),
                stroke_width=1,
                stroke_fill=(0, 0, 0),
            )
            current_y += height + 4

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def overlay_timestamp(image, timestamp: float, frame_idx: int) -> None:
    """Stamp the video timestamp on the annotated frame (bottom-left)."""
    label = f"{timestamp:.2f}s  frame {frame_idx}"
    cv2.putText(
        image, label, (10, image.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4,
    )
    cv2.putText(
        image, label, (10, image.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
    )


def report_new_plates(
    dual_results: list[DualPlateResult],
    frame_idx: int,
    fps: float,
    first_seen: dict[str, tuple[int, float, float, float]],
    counts: Counter[str],
) -> None:
    """Print plates from this frame's results that have not been seen yet."""
    timestamp = frame_idx / fps
    for dual in dual_results:
        plate = dual.combined_text
        if not plate:
            continue
        counts[plate] += 1
        if plate in first_seen:
            continue
        first_seen[plate] = (
            frame_idx,
            dual.detection.confidence,
            dual.khmer_confidence,
            dual.number_confidence,
        )
        print(
            f"[{timestamp:8.2f}s] plate '{plate}' "
            f"(detection {dual.detection.confidence:.2f}, "
            f"khmer '{dual.khmer_text}' {dual.khmer_confidence:.2f}, "
            f"number '{dual.number_text}' {dual.number_confidence:.2f}) "
            f"- frame {frame_idx}"
        )
        # Show what each engine actually returned, including the parts
        # that were filtered out of the combined plate text.
        if dual.khmer_ocr is not None and dual.khmer_ocr.text:
            print(
                f"    kiri-ocr raw: '{dual.khmer_ocr.text}' "
                f"(conf {dual.khmer_confidence:.2f})"
            )
        if dual.number_ocr is not None and dual.number_ocr.text:
            region = (
                f", region '{dual.number_ocr.region}'"
                if dual.number_ocr.region
                else ""
            )
            print(
                f"    cct raw: '{dual.number_ocr.text}' "
                f"(conf {dual.number_confidence:.2f}{region})"
            )


def print_summary(
    first_seen: dict[str, tuple[int, float, float, float]],
    counts: Counter[str],
    frame_idx: int,
    fps: float,
) -> None:
    """Print how many unique plates were found and when each was first seen."""
    print(
        f"\nDone: {len(counts)} unique plate(s), {sum(counts.values())} "
        f"detection(s) over {frame_idx} frames."
    )
    for plate, (first_frame, det_conf, kh_conf, num_conf) in sorted(
        first_seen.items(), key=lambda kv: kv[1][0]
    ):
        print(
            f"  {plate}: seen {counts[plate]}x, first at {first_frame / fps:.2f}s "
            f"(detection {det_conf:.2f}, khmer {kh_conf:.2f}, number {num_conf:.2f})"
        )


def show_frame(annotated, delay_ms: int) -> tuple[str, str]:
    """Show a frame in the video window.

    Returns ('shown', ''), ('quit', '') when q/ESC was pressed, or
    ('nodisplay', <reason>) if no display window could be opened.
    """
    try:
        cv2.imshow(WINDOW_NAME, annotated)
    except cv2.error as exc:
        return "nodisplay", str(exc).splitlines()[0]
    key = cv2.waitKey(delay_ms) & 0xFF
    return ("quit", "") if key in (ord("q"), 27) else ("shown", "")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect and OCR license plates in a video with Khmer + "
        "number OCR, drawing boxes and showing a playback window. "
        "Press 'q' or ESC to quit."
    )
    parser.add_argument(
        "video", nargs="?", default=DEFAULT_VIDEO,
        help=f"video path (default: {DEFAULT_VIDEO})",
    )
    parser.add_argument(
        "--step", type=int, default=1,
        help="process every Nth frame (1 = every frame; larger = faster)",
    )
    parser.add_argument(
        "--no-display", action="store_true", help="do not open the video window"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.is_file():
        print(f"Video file not found: {video_path}", file=sys.stderr)
        print(
            "Usage: python3 detect-plate-with-khmer-ocr-from-live-video.py "
            "[video_path] [--step N] [--no-display]",
            file=sys.stderr,
        )
        return 1

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open video: {video_path}", file=sys.stderr)
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or math.isnan(fps):  # missing, zero, or NaN
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # One detector + cct OCR via ALPR; KiriOCR runs separately on the same crop.
    alpr = build_cct_alpr()
    khmer_ocr = KiriOCR()
    display = not args.no_display

    # combined plate text -> (frame index, detection confidence, khmer OCR
    # confidence, number OCR confidence)
    first_seen: dict[str, tuple[int, float, float, float]] = {}
    counts: Counter[str] = Counter()
    frame_idx = 0
    print(
        f"Processing {video_path} ({fps:.1f} fps, ~{total_frames} frames, "
        f"every {args.step}th frame){'' if display else ' (no display)'}"
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_start = time.perf_counter()
            annotated = frame
            if frame_idx % args.step == 0:
                dual_results = process_frame(frame, alpr, khmer_ocr)
                annotated = draw_dual_predictions(frame, dual_results)
                overlay_timestamp(annotated, frame_idx / fps, frame_idx)
                report_new_plates(
                    dual_results, frame_idx, fps, first_seen, counts
                )
            if display:
                # Pace playback to the video's fps when inference is faster.
                elapsed_ms = (time.perf_counter() - t_start) * 1000
                delay = max(1, int(1000 / fps - elapsed_ms))
                status, message = show_frame(annotated, delay)
                if status == "nodisplay":
                    display = False
                    print(
                        f"Could not open a display window: {message}",
                        file=sys.stderr,
                    )
                elif status == "quit":
                    break
            if frame_idx and frame_idx % 300 == 0:
                print(f"... processed {frame_idx} frames", file=sys.stderr)
            frame_idx += 1
    finally:
        cap.release()
        if display:
            cv2.destroyAllWindows()

    print_summary(first_seen, counts, frame_idx, fps)
    return 0


if __name__ == "__main__":
    sys.exit(main())
