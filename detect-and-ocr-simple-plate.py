from fast_alpr import ALPR

# You can also initialize the ALPR with custom plate detection and OCR models.
alpr = ALPR(
    detector_model="yolo-v9-t-384-license-plate-end2end",
    ocr_model="cct-xs-v2-global-model",
    # Force CPU inference: don't let ONNX Runtime auto-select GPU providers.
    ocr_device="cpu",
    ocr_providers=["CPUExecutionProvider"],
    detector_providers=["CPUExecutionProvider"],
)

# The "assets/test_image.png" can be found in repo root dir
#alpr_results = alpr.predict("assets/test_image.png")
alpr_results = alpr.predict("moto-kh.jpg")
print(alpr_results)
