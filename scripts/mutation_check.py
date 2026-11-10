"""Run curated production-code mutations in disposable copies of the checkout.

This is a targeted regression audit, not an exhaustive mutation score. Each
mutation must parse and must produce a test assertion failure to be counted as
killed. Collection errors and timeouts are reported separately and fail the run.
The test database is disposable; never point DATABASE_URL at production data.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# name, file, original fragment, replacement fragment
MUTATIONS = [
    ("short-vector", "src/schemas/embedding.py", "min_length=512", "min_length=1"),
    (
        "nonfinite-vector",
        "src/schemas/embedding.py",
        "allow_inf_nan=False",
        "allow_inf_nan=True",
    ),
    ("zero-vector", "src/schemas/embedding.py", "if scale == 0:", "if False:"),
    (
        "wrong-normalization",
        "src/schemas/embedding.py",
        "return [value / norm for value in scaled]",
        "return scaled",
    ),
    (
        "inactive-face",
        "src/services/recognition.py",
        ".where(Person.is_active.is_(True))",
        "",
    ),
    (
        "threshold-equality",
        "src/services/recognition.py",
        "distance < settings.SIMILARITY_THRESHOLD",
        "distance <= settings.SIMILARITY_THRESHOLD",
    ),
    (
        "threshold-inverted",
        "src/services/recognition.py",
        "distance < settings.SIMILARITY_THRESHOLD",
        "distance > settings.SIMILARITY_THRESHOLD",
    ),
    (
        "furthest-face",
        "src/services/recognition.py",
        '.order_by("distance")',
        ".order_by(Person.embedding.cosine_distance(embedding).desc())",
    ),
    (
        "vector-overfetch",
        "src/services/recognition.py",
        ".options(defer(Person.embedding))",
        "",
    ),
    (
        "duplicate-insert",
        "src/services/attendance.py",
        '.on_conflict_do_nothing(constraint="uq_person_attendance_daily")',
        "",
    ),
    (
        "missing-commit",
        "src/services/attendance.py",
        "await self.db.commit()",
        "await self.db.flush()",
    ),
    (
        "cache-no-day",
        "src/services/attendance.py",
        'f"attendance:{person_id}:{today}"',
        'f"attendance:{person_id}"',
    ),
    (
        "cache-one-second",
        "src/services/attendance.py",
        'self.cache.setex(key, 43200, "marked")',
        'self.cache.setex(key, 1, "marked")',
    ),
    (
        "cache-hit-ignored",
        "src/services/attendance.py",
        "if await self._is_recently_marked(cache_key):",
        "if False:",
    ),
    ("confidence-inverted", "src/routers/attendance.py", "1.0 - distance", "distance"),
    (
        "history-no-filter",
        "src/routers/attendance.py",
        "query = query.where(Attendance.date == filter_date)",
        "query = query",
    ),
    ("history-no-offset", "src/routers/attendance.py", ".offset(skip)", ".offset(0)"),
    (
        "history-no-tiebreak",
        "src/routers/attendance.py",
        "Attendance.created_at.desc(), Attendance.id.desc()",
        "Attendance.created_at.desc()",
    ),
    (
        "registration-race",
        "src/routers/persons.py",
        'await db.execute(text("SELECT pg_advisory_xact_lock(74132901)"))',
        "pass",
    ),
    (
        "api-key-bypass",
        "src/utils/security.py",
        "if not api_key_matches(x_api_key):",
        "if False:",
    ),
    (
        "remote-is-local",
        "src/utils/network.py",
        "return ipaddress.ip_address(host).is_loopback",
        "return True",
    ),
    (
        "socket-auth-bypass",
        "src/routers/web_stream.py",
        'return not settings.API_KEY or api_key_matches(websocket.headers.get("x-api-key"))',
        "return True",
    ),
    (
        "frame-limit-off-by-one",
        "src/routers/web_stream.py",
        "len(data) > settings.MAX_VIDEO_FRAME_BYTES",
        "len(data) >= settings.MAX_VIDEO_FRAME_BYTES",
    ),
    (
        "stalled-peer-retained",
        "src/routers/web_stream.py",
        "self.disconnect(connection)",
        "pass",
    ),
    (
        "cache-circuit-disabled",
        "src/redis_config.py",
        "time.monotonic() + 5.0",
        "time.monotonic() + 0.0",
    ),
    (
        "cross-device-model-drift",
        "src/edge/vision.py",
        'or "buffalo_l"',
        'or ("buffalo_l" if gpu else "buffalo_s")',
    ),
    (
        "rgb-inference",
        "scripts/camera_client.py",
        "faces = app.get(img_copy)",
        "faces = app.get(cv2.cvtColor(img_copy, cv2.COLOR_BGR2RGB))",
    ),
    (
        "track-overlap",
        "scripts/camera_client.py",
        "if self.locked or self.pending:",
        "if self.locked:",
    ),
    (
        "repeat-capture",
        "scripts/camera_client.py",
        "if self.stopped or self.read_id == self.frame_id:",
        "if self.stopped:",
    ),
    (
        "retry-overflow",
        "scripts/camera_client.py",
        "2 ** min(self.consecutive_misses, 16)",
        "2 ** self.consecutive_misses",
    ),
    (
        "duplicate-inference",
        "scripts/camera_client.py",
        "latest_frame is None or latest_frame is previous_frame",
        "latest_frame is None",
    ),
    (
        "shared-capture-buffer",
        "scripts/camera_client.py",
        "return latest_frame.copy(), latest_frame",
        "return latest_frame, latest_frame",
    ),
    (
        "stale-face-reused",
        "scripts/camera_client.py",
        "                track._matched_face = None\n                if not unmatched_faces:",
        "                if not unmatched_faces:",
    ),
    (
        "wildcard-production-cors",
        "src/config.py",
        'if not self.DEBUG and "*" in origins:',
        "if False:",
    ),
    (
        "blocking-startup-migration",
        "src/main.py",
        'await run_in_threadpool(command.upgrade, alembic_cfg, "head")',
        'command.upgrade(alembic_cfg, "head")',
    ),
    (
        "numpy-face-equality",
        "scripts/camera_client.py",
        "unmatched_faces.pop(best_index)",
        "unmatched_faces.remove(best_face)",
    ),
]


def run_tests(checkout: Path, timeout: float) -> tuple[str, str]:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "--maxfail=1", "--disable-warnings"],
            cwd=checkout,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return "timeout", "Test process exceeded the mutation timeout"
    if result.returncode == 0:
        return "survived", result.stdout
    if (
        result.returncode == 1
        and " failed" in result.stdout
        and "ERROR collecting" not in result.stdout
    ):
        return "killed", result.stdout
    return "invalid", result.stdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("mutation-results.json"))
    parser.add_argument(
        "--only", action="append", help="Run only a named mutation (repeatable)"
    )
    parser.add_argument("--timeout", type=float, default=45.0)
    args = parser.parse_args()
    selected = [m for m in MUTATIONS if not args.only or m[0] in args.only]
    if not selected:
        parser.error("No matching mutations")
    results = []
    with tempfile.TemporaryDirectory(prefix="attendance-mutations-") as temporary:
        checkout = Path(temporary)
        for directory in ["src", "scripts", "tests", "alembic"]:
            shutil.copytree(
                ROOT / directory,
                checkout / directory,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        for name in ["pyproject.toml", "alembic.ini"]:
            shutil.copy2(ROOT / name, checkout / name)
        outcome, output = run_tests(checkout, args.timeout)
        if outcome != "survived":
            print("Unmodified baseline failed:\n" + output, flush=True)
            return 1
        print("Unmodified baseline passed.", flush=True)
        for name, filename, old, new in selected:
            file = checkout / filename
            original = file.read_text()
            if original.count(old) != 1:
                results.append(
                    {
                        "name": name,
                        "outcome": "invalid",
                        "reason": "Mutation fragment is not unique",
                    }
                )
                continue
            mutant = original.replace(old, new, 1)
            ast.parse(mutant, filename=filename)
            file.write_text(mutant)
            try:
                outcome, output = run_tests(checkout, args.timeout)
            finally:
                file.write_text(original)
            results.append({"name": name, "outcome": outcome, "output": output[-6000:]})
            print(f"{name}: {outcome}", flush=True)
    args.output.write_text(
        json.dumps(
            {"scope": "targeted production mutations", "results": results}, indent=2
        )
        + "\n"
    )
    killed = sum(r["outcome"] == "killed" for r in results)
    print(f"{killed}/{len(results)} killed; report: {args.output}", flush=True)
    return 0 if killed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
