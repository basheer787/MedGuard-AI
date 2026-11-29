"""Restrict clinician and radiologist visibility to assigned patients."""
from alembic import op
import sqlalchemy as sa

revision = "0005_patient_assignments"
down_revision = "0004_ai_workflows"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "patient_assignments",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("patient_id", sa.Integer(), sa.ForeignKey("patients.id", ondelete="CASCADE"), nullable=False),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="CASCADE"), nullable=False),
        sa.Column("assigned_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("patient_id", "user_id", name="uq_patient_user_assignment"),
    )
    for name in ("id", "patient_id", "user_id", "assigned_by"):
        op.create_index(f"ix_patient_assignments_{name}", "patient_assignments", [name])


def downgrade() -> None:
    op.drop_table("patient_assignments")
