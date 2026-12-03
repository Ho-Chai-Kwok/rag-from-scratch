from chunking import Chunk, build_chunks, fixed_chunks, section_chunks
from evaluate import is_hit, load_eval
from retrievers import BM25Retriever, reciprocal_rank_fusion


def c(i: str, text: str = "x", doc: str = "d") -> Chunk:
    return Chunk(i, doc, text)


def test_fixed_chunks_overlap_and_cover_the_text():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = fixed_chunks("d", text, size=300, overlap=50)
    assert len(chunks) > 5
    assert chunks[0].text.split()[-1] in chunks[1].text  # overlap carries words across
    assert chunks[-1].text.endswith("word499")


def test_section_chunks_follow_headings():
    text = "Title: Demo\n\nIntro text\n\nFirst\n=====\n\nalpha\n\nSecond\n------\n\nbeta\n"
    chunks = section_chunks("d", text)
    headings = [ch.heading for ch in chunks]
    assert "Demo > First" in headings and "Demo > Second" in headings


def test_rrf_rewards_agreement():
    a, b, x, y = c("a"), c("b"), c("x"), c("y")
    fused = reciprocal_rank_fusion([[x, a, b], [y, a, b]])
    assert fused[0].id == "a"


def test_bm25_finds_exact_terms():
    chunks = [c("1", "stub files use the pyi extension"), c("2", "indent with four spaces"), c("3", "naming rules")]
    assert BM25Retriever(chunks).search("what extension do stub files use", 1)[0].id == "1"


def test_every_eval_question_is_answerable_from_the_corpus():
    chunks = build_chunks("section")
    for item in load_eval():
        assert any(is_hit(ch, item) for ch in chunks), item["id"]
