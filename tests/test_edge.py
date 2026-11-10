"""Synthetic frames and clocks exercise edge logic without models or cameras."""

import asyncio
import importlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.edge.vision import create_face_analyzer, get_blur_score


@pytest.mark.parametrize("gpu", [True, False])
@pytest.mark.parametrize("model", ["", "deployment-model"])
def test_both_devices_use_same_embedding_space(monkeypatch, gpu, model):
    monkeypatch.setenv("FACE_MODEL_NAME", model)
    providers = ["CPUExecutionProvider"] + (["CUDAExecutionProvider"] if gpu else [])
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(get_available_providers=lambda: providers),
    )
    analyzer = Mock()
    factory = Mock(return_value=analyzer)
    monkeypatch.setitem(
        sys.modules, "insightface.app", SimpleNamespace(FaceAnalysis=factory)
    )
    assert create_face_analyzer() is analyzer
    assert factory.call_args.kwargs["name"] == (model or "buffalo_l")
    assert analyzer.prepare.call_args.kwargs["ctx_id"] == (0 if gpu else -1)
    assert factory.call_args.kwargs["providers"][0] == (
        "CUDAExecutionProvider" if gpu else "CPUExecutionProvider"
    )


def test_quality_gate_distinguishes_detail_from_blur():
    assert get_blur_score(np.zeros((0, 0), dtype=np.uint8)) == 0
    assert get_blur_score(np.full((20, 20), 128, dtype=np.uint8)) == 0
    checker = (np.indices((20, 20)).sum(axis=0) % 2 * 255).astype(np.uint8)
    assert get_blur_score(checker) > 1000


@pytest.fixture
def camera():
    # Import must not open a webcam, download a model or start a socket thread.
    module = importlib.import_module("scripts.camera_client")
    assert module.app is None and module.ws_client is None
    return module


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ([0, 0, 10, 10], [0, 0, 10, 10], 1),
        ([0, 0, 1, 1], [2, 2, 3, 3], 0),
        ([0, 0, 0, 0], [0, 0, 0, 0], 0),
        ([0, 0, 10, 10], [5, 0, 15, 10], 1 / 3),
    ],
)
def test_iou_uses_intersection_over_union(camera, a, b, expected):
    assert camera.iou(a, b) == pytest.approx(expected)


def test_running_statistics_matches_independent_numpy_reference(camera):
    stats = camera.RollingStats()
    assert stats.std == 0
    for value in [2.0, 7.0, 1.0, 9.0, 4.0]:
        stats.update(value)
    assert stats.mean == pytest.approx(np.mean([2.0, 7.0, 1.0, 9.0, 4.0]))
    assert stats.std == pytest.approx(np.std([2.0, 7.0, 1.0, 9.0, 4.0], ddof=1))


def test_fps_uses_elapsed_monotonic_time(camera, monkeypatch):
    ticks = iter([10.0, 10.1, 10.2, 13.0])
    monkeypatch.setattr(camera.time, "monotonic", lambda: next(ticks))
    fps = camera.FpsMeter(alpha=1, assumed_fps=15)
    for _ in range(4):
        fps.tick()
    assert fps.fps == pytest.approx(10)
    assert fps.frames_for(0.3) == 3
    assert fps.frames_for(0) == 1


def test_track_inflight_and_retry_cap(camera):
    track = camera.FaceTrack(1, [0, 0, 100, 100])
    track.last_attempt = 100
    track.pending = True
    assert not track.can_attempt(200)
    track.pending = False
    track.locked = True
    assert not track.can_attempt(200)
    track.locked = False
    track.consecutive_misses = 10000
    assert not track.can_attempt(105)
    assert track.can_attempt(111)


async def test_frame_queue_keeps_latest_when_producer_bursts(camera):
    # Test the actual loop-owned queue callback, bypassing the network thread.
    stream = object.__new__(camera.AsyncWebSocketClient)
    stream.queue = asyncio.Queue(maxsize=1)
    for frame in [b"old", b"older", b"latest"]:
        stream._offer_frame(frame)
    assert stream.queue.qsize() == 1
    assert await stream.queue.get() == b"latest"


def test_capture_never_reprocesses_same_frame(camera):
    cam = object.__new__(camera.ThreadedCamera)
    import threading

    cam.lock = threading.Lock()
    cam.stopped = False
    cam.read_id = -1
    cam.frame_id = 0
    cam.ret = True
    cam.frame = np.zeros((2, 2, 3), dtype=np.uint8)
    ok, frame = cam.read()
    assert ok
    frame[:] = 255
    assert not cam.frame.any(), "Consumers must not mutate capture buffers"
    assert cam.read() == (False, None)
    cam.frame_id += 1
    assert cam.read()[0]
    cam.stopped = True
    assert cam.read() == (False, None)


def test_failed_recognition_releases_capacity_and_pending(camera, monkeypatch):
    track = camera.FaceTrack(1, [0, 0, 10, 10])
    track.pending = True
    monkeypatch.setattr(camera, "tracks", {1: track})
    monkeypatch.setattr(
        camera,
        "http_local",
        SimpleNamespace(session=Mock(post=Mock(side_effect=ConnectionError()))),
    )
    assert camera.recognition_slots.acquire(blocking=False)
    camera.verify_face_worker([1.0] * 512, 1)
    assert not track.pending and track.consecutive_misses == 1
    assert camera.recognition_slots.acquire(blocking=False)
    camera.recognition_slots.release()


def test_ai_uses_bgr_and_clears_stale_face_matches(camera, monkeypatch):
    monkeypatch.setattr(camera, "running", True)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[:, :, 0] = 255
    track = camera.FaceTrack(1, [0, 0, 50, 50])
    track._matched_face = object()
    second_track = camera.FaceTrack(2, [50, 0, 100, 50])
    second_track._matched_face = object()
    monkeypatch.setattr(camera, "tracks", {1: track, 2: second_track})
    monkeypatch.setattr(
        camera, "latest_frame_snapshot", lambda previous=None: (frame, frame)
    )
    monkeypatch.setattr(camera, "get_brightness", lambda frame: 128)
    monkeypatch.setattr(camera.frame_ready, "wait", lambda timeout: True)

    def detect(received):
        np.testing.assert_array_equal(received, frame)
        monkeypatch.setattr(camera, "running", False)
        return []

    monkeypatch.setattr(camera, "app", SimpleNamespace(get=detect))
    camera.ai_worker()
    assert track._matched_face is None
    assert second_track._matched_face is None


def test_snapshot_deduplicates_racing_event_notifications(camera, monkeypatch):
    source = np.ones((2, 2, 3), dtype=np.uint8)
    monkeypatch.setattr(camera, "latest_frame", source)
    snapshot, token = camera.latest_frame_snapshot()
    assert token is source and snapshot is not source
    snapshot[:] = 7
    assert np.all(source == 1)
    snapshot, same_token = camera.latest_frame_snapshot(token)
    assert snapshot is None and same_token is source
    monkeypatch.setattr(camera, "latest_frame", source.copy())
    snapshot, new_token = camera.latest_frame_snapshot(token)
    assert snapshot is not None and new_token is not token


def test_face_assignment_never_compares_numpy_backed_faces_for_equality(
    camera, monkeypatch
):
    class Face:
        def __init__(self, bbox):
            self.bbox = np.array(bbox)
            self.det_score = 0.99
            self.embedding = np.ones(512)

        def __eq__(self, other):
            raise ValueError("Array-backed face equality is ambiguous")

    unmatched = Face([70, 10, 95, 35])
    matched = Face([0, 0, 50, 50])
    track = camera.FaceTrack(1, [0, 0, 50, 50])
    track.locked = True
    monkeypatch.setattr(camera, "tracks", {1: track})
    monkeypatch.setattr(camera, "_next_track_id", 1)
    monkeypatch.setattr(camera, "running", True)
    monkeypatch.setattr(camera.frame_ready, "wait", lambda timeout: True)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    monkeypatch.setattr(
        camera, "latest_frame_snapshot", lambda previous=None: (frame, frame)
    )
    monkeypatch.setattr(camera, "get_brightness", lambda frame: 128)

    def detect(frame):
        camera.running = False
        return [unmatched, matched]

    monkeypatch.setattr(camera, "app", SimpleNamespace(get=detect))
    camera.ai_worker()
    assert track._matched_face is matched
    assert len(camera.tracks) == 2
