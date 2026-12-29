"""Fast tests: no network, no API key, no model download."""
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda

from regassist.answer import Answer, Citation, build_chain
from regassist.documents import clean, split_pages
from regassist.retrieval import RegulationRetriever, SearchIndex, reciprocal_rank_fusion, tokenize

SOURCE = {"id": "demo", "title": "Demo rule"}
PAGES = [
    "Banks must hold enough liquid assets to survive a stress of 30 calendar days.",
    "Expected shortfall is computed at the 97.5th percentile, one-tailed confidence level.",
    "The board of directors approves the risk tolerance at least once a year.",
]


@pytest.fixture
def index():
    return SearchIndex(split_pages(PAGES, SOURCE), DeterministicFakeEmbedding(size=32), cache=False)


class FakeModel:
    """Stands in for a chat model and returns a fixed structured answer."""

    def __init__(self, answer):
        self.answer = answer

    def with_structured_output(self, schema, **kwargs):
        return RunnableLambda(lambda prompt: self.answer)


def ask(index, answer):
    retriever = RegulationRetriever(index=index, method="bm25", k=1)
    return build_chain(retriever, FakeModel(answer)).invoke("What percentile is expected shortfall computed at?")


def test_clean_joins_lines_but_keeps_paragraphs():
    assert clean("market\nrisk  rules\n\nNext") == "market risk rules\n\nNext"


def test_tokenize_keeps_decimals():
    assert tokenize("The 97.5th percentile (ES).") == ["the", "97.5", "th", "percentile", "es"]


def test_chunks_keep_their_page():
    assert [c.metadata["page"] for c in split_pages(PAGES, SOURCE)] == [1, 2, 3]


def test_fusion_prefers_items_ranked_well_by_both():
    assert reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]])[:2] in ([1, 2], [2, 1])
    assert reciprocal_rank_fusion([[1, 2], [2, 3]])[0] == 2


def test_bm25_finds_the_right_page(index):
    assert index.search("expected shortfall percentile", "bm25", k=1)[0].metadata["page"] == 2


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid"])
def test_every_method_returns_k_distinct_chunks(index, method):
    assert len({d.id for d in index.search("liquid assets", method, k=2)}) == 2


def test_unknown_method_is_rejected(index):
    with pytest.raises(ValueError):
        index.search("x", "magic")


def test_exact_quote_is_verified(index):
    quote = Citation(excerpt=1, quote="computed at the 97.5th  percentile")
    result = ask(index, Answer(answerable=True, answer="97.5th.", citations=[quote]))
    assert result.trusted and result.citations[0].page == 2


def test_invented_quote_is_caught(index):
    quote = Citation(excerpt=1, quote="computed at the 99th percentile")
    result = ask(index, Answer(answerable=True, answer="99th.", citations=[quote]))
    assert not result.citations[0].verified and not result.trusted


def test_citation_to_missing_excerpt_is_caught(index):
    result = ask(index, Answer(answerable=True, answer="x", citations=[Citation(excerpt=9, quote="Banks")]))
    assert not result.trusted


def test_answer_without_citations_is_not_trusted(index):
    assert not ask(index, Answer(answerable=True, answer="Trust me.", citations=[])).trusted
