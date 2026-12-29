"""Checks the test set itself: the evidence must really be on every page listed."""
import re

import pytest
from pypdf import PdfReader

from regassist.documents import PDF_DIR, clean, load_sources
from regassist.evaluate import load_questions


def test_questions_are_complete():
    questions = load_questions()
    ids = {s["id"] for s in load_sources()}
    assert len({q["id"] for q in questions}) == len(questions)
    for q in questions:
        assert (q["source"] in ids and q["pages"]) if q["answerable"] else not q["pages"]


@pytest.mark.skipif(not any(PDF_DIR.glob("*.pdf")), reason="documents not downloaded yet")
def test_evidence_is_on_the_listed_pages():
    readers = {s["id"]: PdfReader(PDF_DIR / f"{s['id']}.pdf") for s in load_sources()}
    for q in load_questions():
        for page in q["pages"]:
            text = re.sub(r"\s+", " ", clean(readers[q["source"]].pages[page - 1].extract_text()))
            assert q["evidence"] in text, f"{q['id']} page {page}"
