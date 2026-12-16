from rag_chatbot.ingest import ingest
from rag_chatbot.retrieve import keyword_query, name_subject, reciprocal_rank_fusion, retrieve
from rag_chatbot.store import Store


def test_keyword_query_quotes_terms_and_drops_stopwords():
    assert keyword_query("What are Martin's hobbies?") == '"martin" OR "hobbies"'
    assert keyword_query('"; DROP TABLE chunks; --') == '"drop" OR "table" OR "chunks"'
    assert keyword_query("the and of") == ""


def test_rrf_favours_ids_in_both_rankings():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 2, 4]])
    top2 = sorted(fused, key=lambda k: -fused[k])[:2]
    assert sorted(top2) == [2, 3]
    assert fused[1] > fused[4]


def test_hybrid_search_rerank_and_gate(tmp_path, knowledge, fake_embedder, fake_reranker):
    store = Store(tmp_path / "i.db")
    report = ingest(store, fake_embedder, knowledge)
    assert report.added == ["bio.md"]  # README.md is skipped
    assert report.chunks == 2

    question = "What does Martin do in his free time? Does he lift weights?"
    hit = retrieve(store, fake_embedder, fake_reranker, question, threshold=0.2)
    assert hit.relevant
    assert hit.passages[0].heading == "Hobbies"
    assert hit.passages[0].vector_rank and hit.passages[0].keyword_rank
    assert hit.best_score == hit.passages[0].relevance >= 0.2
    # the reranker reads the passage with its heading
    query, texts = fake_reranker.calls[-1]
    assert query == question and any(t.startswith("Hobbies\n") for t in texts)

    miss = retrieve(store, fake_embedder, fake_reranker, "What is the capital of France?", threshold=0.2)
    assert not miss.relevant
    assert miss.passages == []


def test_ingest_skips_unchanged_drops_deleted_and_reembeds_on_model_change(tmp_path, knowledge, fake_embedder):
    store = Store(tmp_path / "i.db")
    ingest(store, fake_embedder, knowledge)
    assert ingest(store, fake_embedder, knowledge).unchanged == 1

    class Other(type(fake_embedder)):
        model = "another-model"

    assert ingest(store, Other(), knowledge).added == ["bio.md"]
    (knowledge / "bio.md").unlink()
    assert ingest(store, Other(), knowledge).removed == ["bio.md"]
    assert store.chunk_count() == 0


def test_changing_how_documents_are_cut_reindexes_them(tmp_path, knowledge, fake_embedder):
    store = Store(tmp_path / "i.db")
    ingest(store, fake_embedder, knowledge)
    assert ingest(store, fake_embedder, knowledge).unchanged == 1
    assert ingest(store, fake_embedder, knowledge, max_chars=600).added == ["bio.md"]


def test_the_reranker_decides_order_and_gate(tmp_path, knowledge, fake_embedder):
    store = Store(tmp_path / "i.db")
    ingest(store, fake_embedder, knowledge)

    class Opinionated:
        model = "opinionated"

        def rerank(self, query, passages):
            return [0.9 if p.startswith("Experience") else 0.05 for p in passages]

    r = retrieve(store, fake_embedder, Opinionated(), "Does he lift weights?", threshold=0.5)
    assert [p.heading for p in r.passages] == ["Experience"]  # despite Hobbies matching the words better
    assert [p.heading for p in r.candidates] == ["Experience", "Hobbies"]
    assert r.best_score == 0.9


def test_name_subject_swaps_pronouns_for_the_name():
    he = ("he", "him", "his")
    assert (
        name_subject("What was his major? Did he like it?", "Martin", he)
        == "What was Martin's major? Did Martin like it?"
    )
    assert name_subject("Ask HIM about the theme", "Martin", he) == "Ask Martin about the theme"
    assert name_subject("What does the chef cook?", "Martin", he) == "What does the chef cook?"  # words, not parts
    assert (
        name_subject("Where did she study? Ask her.", "Ana", ("she", "her", "her")) == "Where did Ana study? Ask Ana."
    )


def test_the_reranker_reads_the_named_question_and_labelled_passages(tmp_path, knowledge, fake_embedder, fake_reranker):
    store = Store(tmp_path / "i.db")
    ingest(store, fake_embedder, knowledge)
    retrieve(
        store,
        fake_embedder,
        fake_reranker,
        "Does he lift?",
        threshold=0.1,
        rerank_query="Does Martin lift?",
        subject_label="About Martin Murtiono.\n",
    )
    query, texts = fake_reranker.calls[-1]
    assert query == "Does Martin lift?"
    assert all(t.startswith("About Martin Murtiono.\n") for t in texts)
