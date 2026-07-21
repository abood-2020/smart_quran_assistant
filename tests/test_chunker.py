from ingestion.chunker import (
    ChunkingStats,
    ParsedDocument,
    build_embedding_text,
    build_sentence_overlap,
    chunk_paragraphs,
    chunk_paragraphs_with_metadata,
    format_ref,
    is_likely_heading,
    parse_entry,
    split_long_sentence,
    split_oversized_paragraph,
)


def test_format_ref_single_ayah():
    assert format_ref("2", "255", "255") == "2:255"


def test_format_ref_range():
    assert format_ref("9", "118", "119") == "9:118-119"


def test_parse_entry_builds_ref_and_joins_paragraphs():
    entry = {
        "sora_no": "1",
        "ayat_from": "6",
        "ayat_to": "6",
        "tafseer_id": "45",
        "page_from": "137",
        "page_to": "139",
        "part": "1",
        "detail_without_tashkeel": ["فقرة أولى", "فقرة ثانية"],
    }
    doc = parse_entry(entry, source_book="تفسير ابن كثير")
    assert doc.ref == "1:6"
    assert doc.source_book == "تفسير ابن كثير"
    assert doc.text == "فقرة أولى فقرة ثانية"
    assert doc.metadata["tafseer_id"] == "45"


# --- Strict size limits ------------------------------------------------------


def test_chunk_paragraphs_respects_max_words():
    paragraphs = ["كلمة واحدة اثنان ثلاثة أربعة خمسة"] * 100  # 6 words * 100 = 600 words
    chunks = chunk_paragraphs(paragraphs, max_words=50, overlap_words=10)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 50 for c in chunks)


def test_overlap_never_causes_size_overflow():
    # Paragraphs with real sentences so overlap is sentence-based, not just a
    # word-level fallback -- exercises the overlap+piece budget check directly.
    paragraphs = [f"هذه الجملة رقم {i} في هذا النص الطويل جدا حقا." for i in range(80)]
    chunks = chunk_paragraphs(paragraphs, target_words=60, max_words=80, overlap_words=30)
    assert all(len(c.split()) <= 80 for c in chunks)


def test_500_word_single_sentence_is_split_correctly():
    single_sentence = " ".join(f"كلمة{i}" for i in range(500))  # one sentence, no punctuation
    pieces = split_oversized_paragraph(single_sentence, max_words=250)
    assert all(len(p.split()) <= 250 for p in pieces)
    assert sum(len(p.split()) for p in pieces) == 500
    # deterministic, order-preserving reconstruction
    assert " ".join(pieces).split() == single_sentence.split()


def test_split_long_sentence_bounds_every_piece():
    sentence = " ".join(f"w{i}" for i in range(37))
    pieces = split_long_sentence(sentence, max_words=10)
    assert all(len(p.split()) <= 10 for p in pieces)
    assert sum(len(p.split()) for p in pieces) == 37


def test_split_long_sentence_leaves_short_sentence_untouched():
    assert split_long_sentence("كلمة واحدة", max_words=10) == ["كلمة واحدة"]


# --- Oversized paragraph / sentence-boundary splitting ------------------------


def test_split_oversized_paragraph_uses_sentence_boundaries():
    sentence = "هذه جملة قصيرة. " * 100
    pieces = split_oversized_paragraph(sentence, max_words=20)
    assert len(pieces) > 1
    assert all(len(p.split()) <= 20 for p in pieces)


def test_split_oversized_paragraph_leaves_short_paragraph_untouched():
    short = "فقرة قصيرة جدا"
    assert split_oversized_paragraph(short, max_words=350) == [short]


def test_split_oversized_paragraph_handles_one_sentence_exceeding_limit():
    """A paragraph made of multiple sentences where ONE sentence alone exceeds
    max_words must still produce only <=max_words pieces (the original bug)."""
    long_sentence = " ".join(f"w{i}" for i in range(60)) + "."
    paragraph = f"جملة قصيرة. {long_sentence} جملة أخرى قصيرة."
    pieces = split_oversized_paragraph(paragraph, max_words=20)
    assert all(len(p.split()) <= 20 for p in pieces)


def test_split_oversized_paragraph_tracks_stats():
    stats = ChunkingStats()
    long_sentence = " ".join(f"w{i}" for i in range(60))
    split_oversized_paragraph(long_sentence, max_words=20, stats=stats)
    assert stats.oversized_sentences_split == 1


# --- Sentence-aware overlap ---------------------------------------------------


def test_overlap_starts_at_a_complete_sentence_boundary():
    chunk_text = "الجملة الأولى في النص. الجملة الثانية هنا. الجملة الثالثة والأخيرة الآن."
    overlap = build_sentence_overlap(chunk_text, max_overlap_words=6)
    assert overlap.strip() == "الجملة الثالثة والأخيرة الآن."
    assert chunk_text.endswith(overlap)


def test_overlap_prefers_multiple_complete_sentences_within_budget():
    # sentence word counts: 2, 3, 3 -- budget=6 fits exactly the last two (6 words),
    # adding the first would total 8 and overflow the budget.
    chunk_text = "الأولى قصيرة. الثانية قصيرة أيضا. الثالثة القصيرة الأخيرة."
    overlap = build_sentence_overlap(chunk_text, max_overlap_words=6)
    assert overlap.startswith("الثانية")
    assert overlap.endswith("الأخيرة.")


def test_overlap_falls_back_to_word_level_when_last_sentence_too_long():
    long_sentence = " ".join(f"w{i}" for i in range(40)) + "."
    chunk_text = f"جملة قصيرة. {long_sentence}"
    overlap = build_sentence_overlap(chunk_text, max_overlap_words=5)
    assert len(overlap.split()) == 5
    assert overlap.split() == long_sentence.split()[-5:]


def test_overlap_word_fallback_is_used_in_full_pipeline_for_oversized_sentence():
    """Regression for the "middle of a hadith narration" bug: when a chunk's
    content has no sentence punctuation at all (a raw run-on block), overlap must
    still degrade to a bounded word-level tail rather than exceeding the budget."""
    paragraphs = [" ".join(f"كلمة{i}" for i in range(300))]  # one giant run-on "sentence"
    chunks = chunk_paragraphs(paragraphs, target_words=100, max_words=120, overlap_words=15)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 120 for c in chunks)


# --- Heading / topic-boundary detection ---------------------------------------


def test_known_heading_prefix_is_detected():
    assert is_likely_heading("فصل في فضلها") is True
    assert is_likely_heading("فصل") is True
    assert is_likely_heading("باب ما جاء في الشهرة") is True
    assert is_likely_heading("ذكر أقوال السلف في الحمد") is True
    assert is_likely_heading("تفسير سورة الحجر") is True


def test_structural_basmala_marker_is_detected():
    assert is_likely_heading("بسم الله الرحمن الرحيم") is True


def test_short_normal_sentence_is_not_a_heading():
    # Real, verified non-heading short/unpunctuated fragments from the actual
    # ingested corpus (hadith-grading remarks, attribution phrases) -- exactly the
    # false-positive risk a naive "short + no punctuation" heuristic would hit.
    assert is_likely_heading("رواه البخاري") is False
    assert is_likely_heading("تفرد به أحمد") is False
    assert is_likely_heading("وهذا حديث غريب") is False
    assert is_likely_heading("قال روح فرده خاسئا") is False


def test_properly_punctuated_short_sentence_is_not_a_heading():
    assert is_likely_heading("وهذا معنى صحيح.") is False


def test_long_paragraph_starting_with_heading_word_is_not_a_heading():
    long_text = "فصل " + " ".join(f"كلمة{i}" for i in range(30)) + "."
    assert is_likely_heading(long_text) is False


def test_heading_starts_a_new_chunk():
    paragraphs = [
        "هذا نص عن الموضوع الأول يشرح فكرة معينة بشكل مفصل وطويل بما يكفي.",
        "فصل في فضلها",
        "هذا نص عن الموضوع الثاني بعد الفصل الجديد يشرح فكرة أخرى تماما.",
    ]
    metas, stats = chunk_paragraphs_with_metadata(paragraphs, target_words=5, max_words=250, min_words=1)
    assert stats.heading_triggered_chunks >= 1
    heading_chunk = next(m for m in metas if m.is_heading_started)
    assert heading_chunk.text.startswith("فصل في فضلها")


def test_heading_not_merged_into_previous_topic():
    paragraphs = [
        "هذا نص عن الموضوع الأول.",
        "فصل في فضلها",
        "تكملة الفصل الجديد بعد العنوان مباشرة هنا.",
    ]
    metas, _ = chunk_paragraphs_with_metadata(paragraphs, target_words=200, max_words=250, min_words=1)
    heading_chunk = next(m for m in metas if m.is_heading_started)
    assert "الموضوع الأول" not in heading_chunk.text


def test_heading_flag_does_not_leak_into_later_size_triggered_chunks():
    """Regression: a chunk split off later purely because it hit target/max_words
    must never inherit is_heading_started=True from an earlier heading in the same
    document -- only the chunk that actually opens with the heading piece should
    carry the flag."""
    long_tail = " ".join(f"كلمة{i}" for i in range(500)) + "."
    paragraphs = ["فصل في فضلها", long_tail]
    metas, _ = chunk_paragraphs_with_metadata(paragraphs, target_words=50, max_words=80, min_words=1, overlap_words=10)
    assert len(metas) > 2
    assert metas[0].is_heading_started is True
    assert all(not m.is_heading_started for m in metas[1:])


def test_heading_stays_attached_to_following_content():
    paragraphs = ["فصل في فضلها", "هذا هو محتوى الفصل الجديد الذي يجب أن يبقى مع عنوانه."]
    metas, _ = chunk_paragraphs_with_metadata(paragraphs, target_words=200, max_words=250, min_words=1)
    assert len(metas) == 1
    assert metas[0].is_heading_started is True
    assert "محتوى الفصل الجديد" in metas[0].text


# --- Small/undersized chunk handling ------------------------------------------


def test_undersized_trailing_chunk_is_merged_when_safe():
    paragraphs = [
        # 150 words already exceeds target_words=100 below, forcing a chunk
        # boundary before the short trailing paragraph is even considered.
        " ".join(f"كلمة{i}" for i in range(150)) + ".",
        "ذيل قصير جدا لا يكفي وحده.",
    ]
    metas, stats = chunk_paragraphs_with_metadata(
        paragraphs, target_words=100, max_words=250, min_words=60, overlap_words=10
    )
    assert stats.trailing_chunks_merged == 1
    assert len(metas) == 1


def test_undersized_trailing_chunk_not_merged_across_heading_boundary():
    paragraphs = [
        " ".join(f"كلمة{i}" for i in range(150)) + ".",
        "فصل قصير",
    ]
    metas, stats = chunk_paragraphs_with_metadata(
        paragraphs, target_words=180, max_words=250, min_words=60, overlap_words=10
    )
    assert stats.trailing_chunks_merged == 0
    assert len(metas) == 2
    assert metas[-1].is_heading_started is True


def test_undersized_trailing_chunk_not_merged_if_result_exceeds_max_words():
    paragraphs = [
        " ".join(f"كلمة{i}" for i in range(240)) + ".",
        "ذيل قصير جدا لا يكفي وحده هنا.",
    ]
    metas, stats = chunk_paragraphs_with_metadata(
        paragraphs, target_words=180, max_words=250, min_words=60, overlap_words=5
    )
    assert stats.trailing_chunks_merged == 0
    assert all(m.word_count <= 250 for m in metas)


# --- General behavior ----------------------------------------------------------


def test_chunk_paragraphs_empty_input():
    assert chunk_paragraphs([]) == []
    metas, stats = chunk_paragraphs_with_metadata([])
    assert metas == []
    assert stats.total_chunks == 0


def test_paragraph_order_is_preserved():
    paragraphs = [f"هذه الفقرة رقم {i} وتحتوي على بعض الكلمات هنا." for i in range(10)]
    chunks = chunk_paragraphs(paragraphs, target_words=15, max_words=25, overlap_words=0)
    full_text = " ".join(chunks)
    positions = [full_text.find(f"رقم {i}") for i in range(10)]
    assert positions == sorted(positions)
    assert all(p != -1 for p in positions)


def test_output_is_deterministic():
    paragraphs = ["فقرة اختبار تحتوي على عدة كلمات متكررة هنا."] * 20
    result1 = chunk_paragraphs(paragraphs, target_words=20, max_words=30, overlap_words=5)
    result2 = chunk_paragraphs(paragraphs, target_words=20, max_words=30, overlap_words=5)
    assert result1 == result2


def test_no_empty_chunk_is_returned():
    paragraphs = ["فقرة عادية هنا تحتوي على كلام."] * 5
    chunks = chunk_paragraphs(paragraphs, target_words=10, max_words=15, overlap_words=3)
    assert all(c.strip() for c in chunks)


def test_original_paragraph_list_is_not_mutated():
    paragraphs = ["فقرة أولى", "فقرة ثانية"]
    original_copy = list(paragraphs)
    chunk_paragraphs(paragraphs)
    assert paragraphs == original_copy


def test_chunk_metadata_fields_are_consistent():
    paragraphs = [f"هذه الفقرة رقم {i} وتحتوي على كلمات إضافية هنا لملء المساحة." for i in range(20)]
    metas, _ = chunk_paragraphs_with_metadata(paragraphs, target_words=30, max_words=40, overlap_words=5)
    assert len(metas) > 1
    for i, meta in enumerate(metas):
        assert meta.chunk_index == i
        assert meta.total_chunks == len(metas)
        assert meta.word_count == len(meta.text.split())


# --- build_embedding_text -------------------------------------------------------


def test_build_embedding_text_includes_available_fields_without_mutating_original():
    document = ParsedDocument(
        source_book="تفسير ابن كثير",
        ref="1:6",
        lang="ar",
        text="نص كامل",
        metadata={"part": "1"},
        paragraphs=["نص كامل"],
    )
    chunk_text = "هذا نص القطعة"
    enriched = build_embedding_text(chunk_text, document)
    assert chunk_text in enriched
    assert enriched != chunk_text
    assert "تفسير ابن كثير" in enriched
    assert "1:6" in enriched
    assert "Part: 1" in enriched


def test_build_embedding_text_omits_missing_fields():
    document = ParsedDocument(
        source_book="", ref="", lang="", text="", metadata={}, paragraphs=[]
    )
    chunk_text = "نص القطعة فقط"
    assert build_embedding_text(chunk_text, document) == chunk_text
