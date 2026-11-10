"""Consistent model space and image-quality calculations for both clients."""

import os


def create_face_analyzer():
    # Lazy imports keep CLI parsing and test collection free of model downloads.
    import onnxruntime
    from insightface.app import FaceAnalysis

    gpu = "CUDAExecutionProvider" in onnxruntime.get_available_providers()
    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if gpu
        else ["CPUExecutionProvider"]
    )
    model = os.getenv("FACE_MODEL_NAME", "") or "buffalo_l"
    app = FaceAnalysis(name=model, providers=providers)
    app.prepare(ctx_id=0 if gpu else -1, det_size=(640, 640) if gpu else (416, 416))
    return app


def get_blur_score(gray_crop):
    import cv2

    if gray_crop.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())
