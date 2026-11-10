"""Indexes for bounded, deterministic attendance history queries.

Revision ID: b02d5c91f410
Revises: 316b458235e6
"""

import sqlalchemy as sa

from alembic import op

revision = "b02d5c91f410"
down_revision = "316b458235e6"
branch_labels = None
depends_on = None


def _face_index(active_only: bool):
    op.create_index(
        "ix_persons_embedding_cosine",
        "persons",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
        postgresql_where=sa.text("is_active IS true") if active_only else None,
    )


def upgrade():
    op.drop_index("ix_persons_embedding_cosine", table_name="persons")
    _face_index(True)
    op.create_index("ix_attendance_recent", "attendance", ["created_at", "id"])
    op.create_index(
        "ix_attendance_date_recent", "attendance", ["date", "created_at", "id"]
    )


def downgrade():
    op.drop_index("ix_persons_embedding_cosine", table_name="persons")
    _face_index(False)
    op.drop_index("ix_attendance_date_recent", table_name="attendance")
    op.drop_index("ix_attendance_recent", table_name="attendance")
