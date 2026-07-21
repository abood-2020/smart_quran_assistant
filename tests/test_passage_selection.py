"""Post-retrieval evidence-selection tests, using hand-built mocked retrieval
results (no database, no retrieval code exercised) — these test only what happens
after retrieval has already returned candidate chunks."""

from src.assistant.passage_selection import (
    count_enumerated_items,
    detect_expected_item_count,
    segment_into_passages,
    select_best_passage,
)
from src.assistant.schemas import RetrievedChunk
from src.embedding.idf import tokenize


def make_chunk(ref: str, text: str) -> RetrievedChunk:
    surah, ayahs = ref.split(":")
    start, _, end = ayahs.partition("-")
    return RetrievedChunk(
        chunk_id=f"chunk-{ref}",
        chunk_text=text,
        source_book="تفسير ابن كثير",
        ref=ref,
        lang="ar",
        surah=int(surah),
        start_ayah=int(start),
        end_ayah=int(end) if end else int(start),
        distance=0.5,
        lexical_overlap=0.5,
        phrase_overlap=0.5,
        score=1.0,
    )


HADITH_TEXT = (
    "ولهذا ثبت في الصحيحين ، عن ابن عمر ؛ أن رسول الله صلى الله عليه وسلم قال : "
    "( بني الإسلام على خمس : شهادة أن لا إله إلا الله ، وإقام الصلاة ، وإيتاء الزكاة ، "
    "وصوم رمضان ، وحج البيت ) ."
)

METAPHOR_TEXT = (
    "والبناء هو نصب القبة ، كما قال رسول الله صلى الله عليه وسلم : "
    "( بني الإسلام على خمس ) أي خمس دعائم ، وهذا لا يكون إلا في الخيام ."
)

FAWASIQ_TEXT = "وقال ابن جرير : وضع الله البيت على أركان الماء ، على أربعة أركان ، قبل أن تخلق الدنيا بألفي عام ."


def test_count_enumerated_items():
    assert count_enumerated_items("شهادة أن لا إله إلا الله ، وإقام الصلاة ، وإيتاء الزكاة") == 3
    assert count_enumerated_items("جملة عادية بدون تعداد") == 1


def test_detect_expected_item_count_from_query():
    assert detect_expected_item_count(tokenize("ما هي أركان الإسلام الخمسة؟")) == 5
    assert detect_expected_item_count(tokenize("أركان الإسلام")) is None


def test_segment_into_passages_splits_on_semicolon_and_period():
    text = "جملة أولى قصيرة جدا هنا ؛ جملة ثانية أطول من الأولى بكثير هنا . جملة ثالثة أيضا طويلة بما فيه الكفاية هنا ."
    passages = segment_into_passages(text)
    assert len(passages) == 3


def test_regression_correct_answer_in_second_chunk():
    """Test 1: the complete hadith is in chunk 2, not chunk 1 (retrieval order)."""
    chunks = [
        make_chunk("21:30-33", METAPHOR_TEXT),
        make_chunk("2:3", HADITH_TEXT),
        make_chunk("2:125-128", FAWASIQ_TEXT),
    ]
    selection = select_best_passage(chunks, "أركان الإسلام")
    assert selection is not None
    assert selection.chunk.ref == "2:3"
    assert selection.item_count == 5
    assert "شهادة أن لا إله إلا الله" in selection.text
    assert "حج البيت" in selection.text


def test_regression_keyword_overlap_only_chunk_rejected():
    """Test 2: chunk 1 has "خمسة أجبل" / "أربعة أركان" keyword noise only; chunk 2 has
    the real answer. The real answer must win despite retrieval-order placement."""
    chunks = [
        make_chunk("2:125-128", "من خمسة أجبل معروفة ، وعلى أربعة أركان ثابتة منذ القدم ."),
        make_chunk("2:3", HADITH_TEXT),
    ]
    selection = select_best_passage(chunks, "أركان الإسلام")
    assert selection is not None
    assert selection.chunk.ref == "2:3"


def test_regression_exact_answer_extracted_not_whole_chunk():
    """Test 3: the answer is one sentence buried inside a long chunk full of
    unrelated commentary — the whole chunk must not be returned as the answer."""
    long_chunk_text = (
        "كلام طويل جدا عن مواضيع أخرى غير متعلقة بالسؤال إطلاقا يمتد لعدة أسطر ويشرح مسائل فقهية "
        "متفرقة عن الزكاة والنفقة والصلة بين الأقارب وأحكام أخرى كثيرة لا علاقة لها بموضوع السؤال . "
        + HADITH_TEXT
        + " ثم يستمر الكلام بعد ذلك في شرح آيات أخرى تماما ولا علاقة له بأركان الإسلام على الإطلاق ."
    )
    chunks = [make_chunk("2:3", long_chunk_text)]
    selection = select_best_passage(chunks, "أركان الإسلام")
    assert selection is not None
    assert selection.text != long_chunk_text
    assert len(selection.text) < len(long_chunk_text)
    assert "شهادة أن لا إله إلا الله" in selection.text
    assert "كلام طويل جدا" not in selection.text


def test_regression_partial_evidence_scores_lower_than_complete():
    """Test 5 (adapted): a passage supporting only Hajj must not outscore a passage
    with the complete enumeration, when both are available."""
    chunks = [
        make_chunk("3:96-97", "وقد وردت الأحاديث المتعددة بأنه أحد أركان الإسلام ودعائمه وقواعده ."),
        make_chunk("2:3", HADITH_TEXT),
    ]
    selection = select_best_passage(chunks, "أركان الإسلام")
    assert selection is not None
    assert selection.chunk.ref == "2:3"


def test_short_and_long_query_forms_select_same_evidence():
    """Test 8: short/long/imperative phrasings must produce the same selection given
    identical mocked retrieval results."""
    chunks = [
        make_chunk("21:30-33", METAPHOR_TEXT),
        make_chunk("2:3", HADITH_TEXT),
        make_chunk("2:125-128", FAWASIQ_TEXT),
    ]
    queries = ["أركان الإسلام", "ما هي أركان الإسلام الخمسة؟", "اذكر أركان الإسلام"]
    selections = [select_best_passage(chunks, q) for q in queries]
    assert all(s is not None and s.chunk.ref == "2:3" for s in selections)
    assert len({s.text for s in selections}) == 1


def test_sparse_incidental_conjunctions_do_not_win_enumeration_bonus():
    """Regression for the production bug: a long passage that quotes the actual
    answer verbatim (as a rhetorical comparison to an unrelated topic) must not
    lose to a different passage whose only advantage is a few incidental "، و"
    conjunctions describing something else entirely -- those aren't a real
    enumeration relevant to the query, just sparse connectors in ordinary prose."""
    correct_text = (
        "( { الله لا إله إلا هو الحي القيوم لا تأخذه سنة ولا نوم له ما في السماوات "
        "وما في الأرض من ذا الذي يشفع عنده إلا بإذنه } )"
    )
    sparse_conjunctions_text = (
        "علم أمره لا محالة ، بأقواله الركيكة التي ليست بفصيحة ، وأفعاله غير الحسنة بل القبيحة ، "
        "وقرآنه الذي يخلد به في النار يوم الحسرة والفضيحة ، وكم من فرق بين قوله تعالى : "
        "( { الله لا إله إلا هو الحي القيوم لا تأخذه سنة ولا نوم له ما في السماوات وما في الأرض "
        "من ذا الذي يشفع عنده إلا بإذنه } ) وبين هذيان مسيلمة الكذاب في كلامه الركيك جدا وأفعاله السيئة أيضا ."
    )
    chunks = [
        make_chunk("2:255", correct_text),
        make_chunk("10:17", sparse_conjunctions_text),
    ]
    selection = select_best_passage(chunks, "الله لا اله الا هو الحي القيوم لا تاخذه سنة ولا نوم")
    assert selection is not None
    assert selection.chunk.ref == "2:255"


def test_no_passage_clears_bar_for_unrelated_query():
    chunks = [make_chunk("2:3", HADITH_TEXT)]
    selection = select_best_passage(chunks, "ما هو الترانزستور في الإلكترونيات؟")
    assert selection is None
