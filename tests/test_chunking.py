from rag_chatbot.chunking import chunk_text, entry_header, heading_of, normalize_text

from .conftest import RESUME


def test_normalizes_pdf_text():
    assert normalize_text("Soft-\nware  engineer\r\n\r\n\r\n•Node") == "Software engineer\n\n• Node"


def test_recognizes_headings():
    assert heading_of("## Work history") == "Work history"
    assert heading_of("EXPERIENCE") == "EXPERIENCE"
    assert heading_of("TECHNICAL SKILLS:") == "TECHNICAL SKILLS"
    assert heading_of("I built it") is None
    assert heading_of("Martin Murtiono") is None


def test_keeps_sections_apart_with_their_headings():
    chunks = chunk_text(RESUME)
    assert [c.heading for c in chunks] == ["Experience", "Hobbies"]
    assert "lifts weights" in chunks[1].text


def test_splits_long_sections_with_overlap_within_the_limit():
    sentences = [f"Sentence number {i} talks about project {i}." for i in range(60)]
    chunks = chunk_text("SUMMARY\n" + " ".join(sentences), max_chars=400, overlap_chars=80)
    assert len(chunks) > 3
    for c in chunks:
        assert c.heading == "SUMMARY"
        assert len(c.text) <= 400
    for prev, cur in zip(chunks, chunks[1:], strict=False):
        carried = cur.text.split("\n\n")[0]  # the end of the previous chunk, repeated
        assert prev.text.endswith(carried), "chunks don't overlap"
        assert carried.startswith("Sentence"), "overlap doesn't start at a sentence"
    for s in sentences:
        assert any(s in c.text for c in chunks), f"lost: {s}"


PDF_RESUME = """Jane Doe
PROFESSIONAL EXPERIENCE
Acme.com
Software Engineering Intern, Search Summer 2022
• Implemented rate limiting across services to mitigate abusive
traffic and improve reliability.
Software Engineering Intern, Payments Summer 2021
• Built a device settings page in React.
Globex
Software Engineer, Part-Time Nov 2020 - May 2021
• Migrated the app to Cloud Run, cutting costs by 30%.
Initech
Data Intern Summer 2019
EDUCATION
State University - Springfield Graduated: May 2024
Major: Computer Science
SKILLS
Languages: Java, Python
"""


def test_resume_entries_get_their_own_chunks_named_after_company_and_role():
    chunks = chunk_text(PDF_RESUME)
    headings = [c.heading for c in chunks]
    assert headings == [
        "",  # the name line above the first section
        "PROFESSIONAL EXPERIENCE › Acme.com › Software Engineering Intern, Search Summer 2022",
        # the company carries over to the next role listed under it
        "PROFESSIONAL EXPERIENCE › Acme.com › Software Engineering Intern, Payments Summer 2021",
        "PROFESSIONAL EXPERIENCE › Globex › Software Engineer, Part-Time Nov 2020 - May 2021",
        # a role with nothing under it is kept
        "PROFESSIONAL EXPERIENCE › Initech › Data Intern Summer 2019",
        "EDUCATION › State University - Springfield Graduated: May 2024",
        "SKILLS",
    ]
    by_heading = {c.heading: c.text for c in chunks}
    # a wrapped bullet line ("traffic and improve reliability.") is not mistaken for a company
    assert "traffic and improve reliability." in by_heading[headings[1]]
    assert "Globex" not in by_heading[headings[2]]  # no entry's bullets spill into the next
    assert by_heading[headings[4]] == "Data Intern Summer 2019"


def test_entry_headers_need_a_date_at_the_end_and_are_not_sentences():
    assert entry_header("Software Engineer, Part-Time Nov 2020 - May 2021")
    assert entry_header("Backend Engineer Jan 2023 – Present")
    assert entry_header("Senior Engineer 2019 - 2021")
    assert not entry_header("He moved to Austin in 2021.")
    assert not entry_header("• Shipped the 2021 redesign")
    assert not entry_header("Languages: Java, Python")
