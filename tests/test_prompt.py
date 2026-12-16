from rag_chatbot.config import Settings
from rag_chatbot.prompt import MarkerFilter, Prompts, Turn, clean_answer
from rag_chatbot.retrieve import Passage


def test_marker_filter_drops_passage_numbers_from_streamed_text():
    f = MarkerFilter()
    pieces = ["He lifts weights [", "2", "] and builds apps [1, ", "3]. Arrays like [a] stay."]
    assert "".join(f.push(p) for p in pieces) + f.flush() == "He lifts weights and builds apps. Arrays like [a] stay."
    assert clean_answer(" He codes [1].  ") == "He codes."


def test_prompts_follow_the_subject_settings():
    p = Prompts(
        Settings(_env_file=None, subject_name="Ada Lovelace", subject_first_name="Ada", subject_pronouns="she/her/her")
    )
    assert "Ada Lovelace's portfolio" in p.system
    assert "her experience" in p.off_topic
    assert p.about_subject.search("What is her favourite language?")
    assert p.about_subject.search("Where did Lovelace study?")
    assert not p.about_subject.search("What is the capital of France?")


def test_messages_fence_passages_and_put_history_before_the_question():
    p = Prompts(Settings(_env_file=None))
    passage = Passage(1, "bio.md", "Hobbies", "Martin lifts weights.", 1, 1, 0.03, 0.8)
    msgs = p.messages("And then?", [passage], [Turn("Does he lift?", "Yes.")])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert "<passages>\n[1]\nHobbies\nMartin lifts weights.\n</passages>" in msgs[-1]["content"]
    assert msgs[-1]["content"].endswith("Question: And then?")
