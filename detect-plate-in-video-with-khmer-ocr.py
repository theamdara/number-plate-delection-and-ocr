"""
Detect license plates in a video with fast-alpr, OCR each detection with two
engines at once, and print the plate text with timestamps.

Two OCR engines are run on every detected plate crop:
  - kiri-ocr: strong on Khmer script (upscaled + white-padded crop, CPU).
  - fast-plate-ocr cct-xs-v2-global-model: strong on plate numbers/Latin
    characters (CPU).

Usage:
    python3 delect-plate-in-video-with-khmer-ocr.py [video_path]

The video path defaults to /tmp/traffic.webm. Every FRAME_STEP-th frame is
scanned (CPU inference is slower than real time on long videos); each plate
is printed the first time it is seen, and a summary is printed at the end.
"""

import math
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from kiri_ocr import OCR

from fast_alpr.alpr import ALPR, BaseOCR, OcrResult

DEFAULT_VIDEO = "/tmp/traffic.webm"
# Scan every Nth frame; 1 scans all frames (slow on CPU for long videos).
FRAME_STEP = 5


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


def main() -> int:
    video_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(DEFAULT_VIDEO)
    if not video_path.is_file():
        print(f"Video file not found: {video_path}", file=sys.stderr)
        print(
            "Usage: python3 delect-plate-in-video-with-khmer-ocr.py [video_path]",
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

    # combined plate text -> (frame index, detection confidence, khmer OCR
    # confidence, number OCR confidence)
    first_seen: dict[str, tuple[int, float, float, float]] = {}
    counts: Counter[str] = Counter()
    frame_idx = 0
    print(
        f"Processing {video_path} ({fps:.1f} fps, ~{total_frames} frames, "
        f"every {FRAME_STEP}th frame)"
    )

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % FRAME_STEP == 0:
            for result in alpr.predict(frame):
                detection = result.detection
                number_res = result.ocr
                crop = crop_plate(frame, detection.bounding_box)
                khmer_res = khmer_ocr.predict(crop)

                khmer_text = khmer_script_only(khmer_res.text) if khmer_res else ""
                number_text = ascii_alnum_upper(number_res.text) if number_res else ""

                # Combine each engine's strong part: Khmer script from kiri-ocr
                # plus ASCII letters/digits from cct.
                combined = khmer_text + number_text
                if not combined:
                    continue

                counts[combined] += 1
                if combined in first_seen:
                    continue

                kh_conf = mean_confidence(khmer_res.confidence) if khmer_res else 0.0
                num_conf = mean_confidence(number_res.confidence) if number_res else 0.0
                first_seen[combined] = (
                    frame_idx,
                    detection.confidence,
                    kh_conf,
                    num_conf,
                )
                timestamp = frame_idx / fps
                print(
                    f"[{timestamp:8.2f}s] plate '{combined}' "
                    f"(detection {detection.confidence:.2f}, "
                    f"khmer '{khmer_text}' {kh_conf:.2f}, "
                    f"number '{number_text}' {num_conf:.2f}) "
                    f"- frame {frame_idx}"
                )
                # Show what each engine actually returned, including the parts
                # that were filtered out of the combined plate text.
                if khmer_res is not None and khmer_res.text:
                    print(f"    kiri-ocr raw: '{khmer_res.text}' (conf {kh_conf:.2f})")
                if number_res is not None and number_res.text:
                    region = f", region '{number_res.region}'" if number_res.region else ""
                    print(
                        f"    cct raw: '{number_res.text}' "
                        f"(conf {num_conf:.2f}{region})"
                    )
        if frame_idx and frame_idx % 300 == 0:
            print(f"... processed {frame_idx} frames", file=sys.stderr)
        frame_idx += 1

    cap.release()

    print(f"\nDone: {len(counts)} unique plate(s), {sum(counts.values())} "
          f"detection(s) over {frame_idx} frames.")
    for plate, (frame_idx_first, det_conf, kh_conf, num_conf) in sorted(
        first_seen.items(), key=lambda kv: kv[1][0]
    ):
        print(
            f"  {plate}: seen {counts[plate]}x, first at {frame_idx_first / fps:.2f}s "
            f"(detection {det_conf:.2f}, khmer {kh_conf:.2f}, number {num_conf:.2f})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
