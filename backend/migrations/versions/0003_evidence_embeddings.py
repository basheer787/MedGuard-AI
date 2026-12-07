"""Persist page chunks and local dense embeddings for hybrid retrieval."""
from alembic import op
import sqlalchemy as sa

revision = "0003_evidence_embeddings"
down_revision = "0002_document_intelligence"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "evidence_chunks",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("document_id", sa.Integer(), sa.ForeignKey("clinical_documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("document_page_id", sa.Integer(), sa.ForeignKey("document_pages.id", ondelete="CASCADE"), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("embedding", sa.JSON(), nullable=True),
        sa.Column("embedding_model", sa.String(length=160), nullable=True),
        sa.UniqueConstraint("document_page_id", "chunk_index", name="uq_evidence_chunk_page_index"),
    )
    op.create_index("ix_evidence_chunks_id", "evidence_chunks", ["id"])
    op.create_index("ix_evidence_chunks_document_id", "evidence_chunks", ["document_id"])
    op.create_index("ix_evidence_chunks_document_page_id", "evidence_chunks", ["document_page_id"])


def downgrade() -> None:
    op.drop_table("evidence_chunks")
