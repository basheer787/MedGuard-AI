"""Add AI execution, discharge summary and evaluation persistence."""
from alembic import op
import sqlalchemy as sa

revision = "0004_ai_workflows"
down_revision = "0003_evidence_embeddings"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "discharge_summaries",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("patient_id", sa.Integer(), sa.ForeignKey("patients.id", ondelete="CASCADE"), nullable=False),
        sa.Column("admission_id", sa.Integer(), sa.ForeignKey("admissions.id", ondelete="SET NULL"), nullable=True),
        sa.Column("created_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("reviewed_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=True),
        sa.Column("content", sa.JSON(), nullable=False), sa.Column("verification", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(32), nullable=False), sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("generation_mode", sa.String(32), nullable=False), sa.Column("review_note", sa.Text(), nullable=True),
        sa.Column("generation_provider", sa.String(40), nullable=True),
        sa.Column("generation_model", sa.String(160), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False), sa.Column("updated_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_discharge_summaries_id", "discharge_summaries", ["id"])
    op.create_index("ix_discharge_summaries_patient_id", "discharge_summaries", ["patient_id"])
    op.create_index("ix_discharge_summaries_admission_id", "discharge_summaries", ["admission_id"])
    op.create_index("ix_discharge_summaries_created_by", "discharge_summaries", ["created_by"])
    op.create_index("ix_discharge_summaries_status", "discharge_summaries", ["status"])
    op.create_index("ix_discharge_summaries_created_at", "discharge_summaries", ["created_at"])
    op.create_table(
        "summary_versions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("summary_id", sa.Integer(), sa.ForeignKey("discharge_summaries.id", ondelete="CASCADE"), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False), sa.Column("content", sa.JSON(), nullable=False),
        sa.Column("changed_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.UniqueConstraint("summary_id", "version", name="uq_summary_version"),
    )
    op.create_index("ix_summary_versions_id", "summary_versions", ["id"])
    op.create_index("ix_summary_versions_summary_id", "summary_versions", ["summary_id"])
    op.create_index("ix_summary_versions_changed_by", "summary_versions", ["changed_by"])
    op.create_table(
        "ai_executions",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("task", sa.String(80), nullable=False), sa.Column("provider", sa.String(40), nullable=False),
        sa.Column("model", sa.String(160), nullable=False), sa.Column("prompt_version", sa.String(40), nullable=False),
        sa.Column("routing_mode", sa.String(20), nullable=False), sa.Column("routing_reason", sa.Text(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False), sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True), sa.Column("estimated_cost", sa.String(80), nullable=False),
        sa.Column("validation_status", sa.String(32), nullable=False), sa.Column("fallback_used", sa.Boolean(), nullable=False),
        sa.Column("outcome", sa.String(32), nullable=False), sa.Column("error_code", sa.String(80), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    for name, col in [("user_id", "user_id"), ("task", "task"), ("outcome", "outcome"), ("created_at", "created_at")]:
        op.create_index(f"ix_ai_executions_{name}", "ai_executions", [col])
    op.create_index("ix_ai_executions_id", "ai_executions", ["id"])
    op.create_table(
        "evaluation_runs",
        sa.Column("id", sa.Integer(), primary_key=True), sa.Column("test_id", sa.String(12), nullable=False),
        sa.Column("description", sa.String(240), nullable=False), sa.Column("expected", sa.JSON(), nullable=False),
        sa.Column("actual", sa.JSON(), nullable=False), sa.Column("status", sa.String(16), nullable=False),
        sa.Column("provider", sa.String(40), nullable=True), sa.Column("model", sa.String(160), nullable=True),
        sa.Column("latency_ms", sa.Integer(), nullable=False), sa.Column("cost_info", sa.String(160), nullable=False),
        sa.Column("error_info", sa.Text(), nullable=True), sa.Column("run_group", sa.String(36), nullable=False),
        sa.Column("created_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    for name in ("id", "test_id", "status", "run_group", "created_by", "created_at"):
        op.create_index(f"ix_evaluation_runs_{name}", "evaluation_runs", [name])


def downgrade() -> None:
    op.drop_table("evaluation_runs")
    op.drop_table("ai_executions")
    op.drop_table("summary_versions")
    op.drop_table("discharge_summaries")
