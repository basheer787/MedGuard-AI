"""Persist model routing telemetry for generated summaries."""
from alembic import op
import sqlalchemy as sa

revision = "0006_summary_model_telemetry"
down_revision = "0005_patient_assignments"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("discharge_summaries", sa.Column("generation_reason", sa.Text(), nullable=True))
    op.add_column("discharge_summaries", sa.Column("generation_latency_ms", sa.Integer(), nullable=False, server_default="0"))
    op.add_column("discharge_summaries", sa.Column("generation_input_tokens", sa.Integer(), nullable=True))
    op.add_column("discharge_summaries", sa.Column("generation_output_tokens", sa.Integer(), nullable=True))
    op.add_column("discharge_summaries", sa.Column("generation_fallback_used", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column("discharge_summaries", sa.Column("generation_cost_estimate", sa.String(160), nullable=False, server_default="local extractive; no model call"))


def downgrade() -> None:
    for column in ("generation_cost_estimate", "generation_fallback_used", "generation_output_tokens",
                   "generation_input_tokens", "generation_latency_ms", "generation_reason"):
        op.drop_column("discharge_summaries", column)
