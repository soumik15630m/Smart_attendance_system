"""Reproducible local DB latency/query-count comparison on a disposable database.

DATABASE_URL must name an attendance_benchmark_* database. This script creates
its schema and synthetic faces; it never connects to a production database.
"""

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkout", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=80)
    args = parser.parse_args()
    if not 30 <= args.samples <= 1000:
        parser.error("--samples must be between 30 and 1000")
    sys.path.insert(0, str(args.checkout))
    from sqlalchemy.engine import make_url

    if not (make_url(os.environ["DATABASE_URL"]).database or "").startswith(
        "attendance_benchmark_"
    ):
        parser.error("Use an isolated attendance_benchmark_* database")
    from sqlalchemy import event, text

    from src.database import AsyncSessionLocal, engine
    from src.models import Base
    from src.models.person import Person
    from src.routers.attendance import get_attendance_history
    from src.services.attendance import AttendanceService
    from src.services.recognition import RecognitionService

    engine.echo = False
    statements = []

    def observe(_conn, _cursor, statement, _parameters, _context, _executemany):
        statements.append(statement)

    class Cache:
        async def get(self, key):
            return None

        async def setex(self, *args):
            pass

        async def close(self):
            pass

    async def run():
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await conn.run_sync(Base.metadata.create_all)
        rng = random.Random(42)
        vectors = [[rng.gauss(0, 1) for _ in range(512)] for _ in range(1000)]
        async with AsyncSessionLocal() as db:
            persons = [
                Person(
                    name=f"Benchmark {i}", employee_id=f"bench-{i}", embedding=vector
                )
                for i, vector in enumerate(vectors)
            ]
            db.add_all(persons)
            await db.commit()
            ids = [person.id for person in persons]
        event.listen(engine.sync_engine, "before_cursor_execute", observe)

        async def recognition(i):
            async with AsyncSessionLocal() as db:
                match = await RecognitionService(db).find_nearest_match(vectors[i])
                assert match and match[0].id == ids[i]

        async def checkin(i):
            async with AsyncSessionLocal() as db:
                _, created = await AttendanceService(db, Cache()).mark_attendance(
                    ids[i], 0.95
                )
                assert created

        async def history(i):
            async with AsyncSessionLocal() as db:
                rows = await get_attendance_history(skip=0, limit=30, date=None, db=db)
                assert len(rows) == 30
                assert rows[0].person.name.startswith("Benchmark ")

        async def measure(fn):
            durations = []
            counts = []
            for i in range(args.samples):
                statements.clear()
                start = time.perf_counter()
                await fn(i)
                durations.append((time.perf_counter() - start) * 1000)
                counts.append(len(statements))
            durations.sort()
            return {
                "median_ms": round(statistics.median(durations), 3),
                "p95_ms": round(durations[int(0.95 * (len(durations) - 1))], 3),
                "sql_statements": statistics.median(counts),
                "samples": len(durations),
            }

        # Warm the connection pool and query compilation before timing.
        for i in range(5):
            await recognition(i)
        results = {
            "recognition": await measure(recognition),
            "first_checkin": await measure(checkin),
            "history_30": await measure(history),
            "faces": len(vectors),
        }
        event.remove(engine.sync_engine, "before_cursor_execute", observe)
        await engine.dispose()
        args.output.write_text(json.dumps(results, indent=2) + "\n")

    asyncio.run(run())


if __name__ == "__main__":
    main()
