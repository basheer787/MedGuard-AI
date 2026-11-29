import os

import pytest

from app.services.retrieval import Passage, embed_passages, embed_query, rank_passages, split_passages, tokenize


def test_chunking_keeps_page_citation_metadata():
    text = ("Synthetic medication reconciliation and discharge instructions. " * 40)
    chunks = split_passages(
        document_id=17,
        filename="synthetic-note.pdf",
        patient_id=8,
        page_number=3,
        extraction_method="pdf_text",
        text=text,
    )
    assert len(chunks) > 1
    assert all(chunk.document_id == 17 and chunk.patient_id == 8 and chunk.page_number == 3 for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_dense_similarity_can_retrieve_a_paraphrase_without_keyword_overlap():
    passage = Passage(
        document_id=1,
        filename="synthetic.pdf",
        patient_id=4,
        page_number=2,
        extraction_method="pdf_text",
        text="Take one tablet every morning",
        chunk_index=0,
        tokens=["take", "one", "tablet", "every", "morning"],
    )
    unrelated = Passage(
        document_id=2,
        filename="other.pdf",
        patient_id=4,
        page_number=1,
        extraction_method="pdf_text",
        text="The clinic is open on Tuesday",
        chunk_index=0,
        tokens=["the", "clinic", "is", "open", "on", "tuesday"],
    )
    ranked = rank_passages(
        "daily medication directions",
        [passage, unrelated],
        query_embedding=[1.0, 0.0],
        passage_embeddings=[[0.95, 0.05], [0.0, 1.0]],
    )
    assert ranked[0][0].document_id == 1
    assert ranked[0][1] > ranked[1][1]


@pytest.mark.skipif(os.getenv("MEDGUARD_RUN_MODEL_TESTS") != "1", reason="Run on demand after installing/caching the local model")
def test_real_minilm_model_retrieves_a_semantic_paraphrase():
    texts = ["Take one tablet every morning", "The clinic is open on Tuesday"]
    passages = [
        Passage(i + 1, f"synthetic-{i}.pdf", 1, 1, "pdf_text", text, 0, tokenize(text))
        for i, text in enumerate(texts)
    ]
    query = "daily medication directions"
    ranked = rank_passages(query, passages, embed_query(query), embed_passages(texts))
    assert len(embed_query(query)) == 384
    assert ranked[0][0].text == texts[0]
