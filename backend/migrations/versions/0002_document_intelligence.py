"""Add patient-linked documents and page-level extraction records."""
from alembic import op
import sqlalchemy as sa

revision = "0002_document_intelligence"
down_revision = "0001_core_security_records"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "clinical_documents",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("patient_id", sa.Integer(), sa.ForeignKey("patients.id", ondelete="CASCADE"), nullable=False),
        sa.Column("admission_id", sa.Integer(), sa.ForeignKey("admissions.id", ondelete="SET NULL"), nullable=True),
        sa.Column("original_filename", sa.String(length=255), nullable=False),
        sa.Column("storage_name", sa.String(length=80), nullable=False),
        sa.Column("media_type", sa.String(length=80), nullable=False),
        sa.Column("file_size", sa.Integer(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("processing_message", sa.String(length=500), nullable=True),
        sa.Column("is_archived", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("uploaded_by", sa.Integer(), sa.ForeignKey("users.id", ondelete="SET NULL"), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_clinical_documents_id", "clinical_documents", ["id"])
    op.create_index("ix_clinical_documents_patient_id", "clinical_documents", ["patient_id"])
    op.create_index("ix_clinical_documents_admission_id", "clinical_documents", ["admission_id"])
    op.create_index("ix_clinical_documents_storage_name", "clinical_documents", ["storage_name"], unique=True)
    op.create_index("ix_clinical_documents_sha256", "clinical_documents", ["sha256"])

    op.create_table(
        "document_pages",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("document_id", sa.Integer(), sa.ForeignKey("clinical_documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=False),
        sa.Column("extracted_text", sa.Text(), nullable=False),
        sa.Column("extraction_method", sa.String(length=32), nullable=False),
        sa.Column("warning", sa.String(length=500), nullable=True),
    )
    op.create_index("ix_document_pages_id", "document_pages", ["id"])
    op.create_index("ix_document_pages_document_id", "document_pages", ["document_id"])


def downgrade() -> None:
    op.drop_table("document_pages")
    op.drop_table("clinical_documents")
