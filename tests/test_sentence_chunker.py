import pytest

from ingestion.sentence_chunker import (
    ChunkingConfig,
    TafsirDocument,
    add_sentence_overlap,
    chunk_tafsir_document,
    clean_arabic_text,
    count_tokens,
    create_size_based_chunks,
    merge_short_sentences,
    split_arabic_sentences,
)

# --- clean_arabic_text ---------------------------------------------------------


def test_clean_removes_html_tags():
    assert clean_arabic_text("<p>نص عربي</p>") == "نص عربي"


def test_clean_decodes_html_entities():
    assert clean_arabic_text("سؤال &amp; جواب") == "سؤال & جواب"


def test_clean_removes_invisible_characters():
    text = "\u200eقال \u200fتعالى: \ufeffنص"
    cleaned = clean_arabic_text(text)
    assert "\u200E" not in cleaned
    assert "\u200F" not in cleaned
    assert "\ufeff" not in cleaned


def test_clean_collapses_repeated_spaces():
    assert clean_arabic_text("كلمة    أخرى") == "كلمة أخرى"


def test_clean_matches_worked_example_from_spec():
    raw_text = "<p>قال تعالى: الله لا إله إلا هو.</p>\n\n\nوهذه آية عظيمة."
    expected = "قال تعالى: الله لا إله إلا هو.\nوهذه آية عظيمة."
    assert clean_arabic_text(raw_text) == expected


def test_clean_preserves_arabic_punctuation_and_diacritics():
    text = "أَقْوَالُ السَّلَفِ فِي الْحَمْدِ ، وَالثَّنَاءِ ؟ إِنَّهُ"
    cleaned = clean_arabic_text(text)
    assert "،" in cleaned
    assert "؟" in cleaned
    assert "َ" in cleaned  # fatha diacritic preserved


def test_clean_preserves_ayah_references_and_parentheses():
    text = "قال تعالى : ( { الله لا إله إلا هو } ) [ البقرة : 255 ]"
    cleaned = clean_arabic_text(text)
    assert "[ البقرة : 255 ]" in cleaned
    assert "( {" in cleaned


def test_clean_preserves_narrator_phrases():
    text = "رضي الله عنه ، قال تعالى ، صلى الله عليه وسلم"
    cleaned = clean_arabic_text(text)
    assert "رضي الله عنه" in cleaned
    assert "قال تعالى" in cleaned
    assert "صلى الله عليه وسلم" in cleaned


# --- split_arabic_sentences ------------------------------------------------------


def test_split_normal_sentences():
    text = "هذه جملة أولى. هذه جملة ثانية."
    sentences = split_arabic_sentences(text)
    assert sentences == ["هذه جملة أولى.", "هذه جملة ثانية."]


def test_split_handles_arabic_question_mark():
    text = "ما معنى الصمد؟ هو الذي يصمد إليه في الحوائج."
    sentences = split_arabic_sentences(text)
    assert len(sentences) == 2
    assert sentences[0].endswith("؟")


def test_split_handles_paragraph_boundaries():
    text = "الفقرة الأولى بدون نقطة نهاية\nالفقرة الثانية منفصلة"
    sentences = split_arabic_sentences(text)
    assert len(sentences) == 2


def test_split_does_not_return_empty_sentences():
    text = "جملة أولى.\n\n\nجملة ثانية.  "
    sentences = split_arabic_sentences(text)
    assert all(s.strip() for s in sentences)


def test_split_preserves_all_words_except_whitespace():
    text = "جملة أولى مفيدة. جملة ثانية أيضا مفيدة."
    sentences = split_arabic_sentences(text)
    original_words = text.split()
    recovered_words = " ".join(sentences).split()
    assert recovered_words == original_words


def test_split_empty_input_returns_empty_list():
    assert split_arabic_sentences("") == []
    assert split_arabic_sentences("   ") == []


def test_split_does_not_split_on_commas_or_colons():
    text = "قال : هذا نص طويل ، فيه فاصلة ، ونقطتان ، لكنه جملة واحدة فقط بدون نهاية."
    sentences = split_arabic_sentences(text)
    assert len(sentences) == 1


# --- merge_short_sentences -------------------------------------------------------


def test_merge_combines_short_fragments():
    sentences = ["قال:", "رضي الله عنه."]
    merged = merge_short_sentences(sentences, min_characters=50)
    assert len(merged) == 1
    assert "قال:" in merged[0]
    assert "رضي الله عنه." in merged[0]


def test_merge_does_not_lose_text():
    sentences = ["قال:", "هذا نص طويل بما فيه الكفاية ليشكل جملة كاملة الآن هنا."]
    merged = merge_short_sentences(sentences, min_characters=20)
    all_words_before = " ".join(sentences).split()
    all_words_after = " ".join(merged).split()
    assert all_words_before == all_words_after


def test_merge_handles_single_short_sentence():
    merged = merge_short_sentences(["قال:"], min_characters=50)
    assert merged == ["قال:"]


def test_merge_handles_empty_input():
    assert merge_short_sentences([], min_characters=50) == []


def test_merge_handles_trailing_fragment():
    sentences = [
        "هذه جملة كاملة وطويلة بما يكفي لتجاوز الحد الأدنى المطلوب هنا فعلا بوضوح.",
        "قال:",
    ]
    merged = merge_short_sentences(sentences, min_characters=30)
    assert len(merged) == 1
    assert merged[0].endswith("قال:")


def test_merge_never_returns_empty_strings():
    sentences = ["قال:", "و", "رضي الله عنه."]
    merged = merge_short_sentences(sentences, min_characters=50)
    assert all(s.strip() for s in merged)


def test_merge_rejects_non_positive_threshold():
    with pytest.raises(ValueError):
        merge_short_sentences(["جملة"], min_characters=0)


# --- count_tokens -----------------------------------------------------------------


def test_count_tokens_uses_word_count_estimate():
    text = "كلمة كلمة كلمة كلمة كلمة"  # 5 words
    assert count_tokens(text) == round(5 * 1.4)


def test_count_tokens_never_returns_zero():
    assert count_tokens("") == 1


# --- create_size_based_chunks ------------------------------------------------------


def _sentence(n_words: int, tag: str = "w") -> str:
    return " ".join(f"{tag}{i}" for i in range(n_words))


def test_chunking_preserves_sentence_order():
    sentences = [f"جملة رقم {i} هنا مع بعض الكلمات الإضافية للطول." for i in range(20)]
    chunks = create_size_based_chunks(sentences, target_tokens=30, max_tokens=50, min_tokens=10)
    flattened = [s for chunk in chunks for s in chunk]
    assert flattened == sentences


def test_chunking_respects_max_tokens():
    sentences = [_sentence(10) for _ in range(30)]
    chunks = create_size_based_chunks(sentences, target_tokens=40, max_tokens=60, min_tokens=10)
    for chunk in chunks:
        total = sum(count_tokens(s) for s in chunk)
        assert total <= 60 or len(chunk) == 1  # single oversized sentence is the only exception


def test_chunking_handles_one_oversized_sentence_without_truncating():
    huge_sentence = _sentence(500)
    sentences = ["جملة قصيرة عادية هنا.", huge_sentence, "جملة أخرى قصيرة هنا أيضا."]
    chunks = create_size_based_chunks(sentences, target_tokens=40, max_tokens=60, min_tokens=10)
    flattened = [s for chunk in chunks for s in chunk]
    assert huge_sentence in flattened
    # the oversized sentence must appear whole, not split into pieces
    assert any(chunk == [huge_sentence] for chunk in chunks)


def test_chunking_empty_input_returns_empty_list():
    assert create_size_based_chunks([]) == []


def test_chunking_merges_small_final_chunk():
    sentences = [_sentence(30) for _ in range(3)] + [_sentence(2)]
    chunks = create_size_based_chunks(sentences, target_tokens=100, max_tokens=200, min_tokens=50)
    last_chunk_tokens = sum(count_tokens(s) for s in chunks[-1])
    assert last_chunk_tokens >= 50 or len(chunks) == 1


def test_chunking_validates_config_ordering():
    with pytest.raises(ValueError):
        create_size_based_chunks(["جملة"], target_tokens=10, max_tokens=5, min_tokens=1)


def test_chunking_validates_config_positivity():
    with pytest.raises(ValueError):
        create_size_based_chunks(["جملة"], target_tokens=10, max_tokens=20, min_tokens=0)


# --- add_sentence_overlap ----------------------------------------------------------


def test_overlap_adds_one_previous_sentence_by_default():
    chunks = [["جملة أولى.", "جملة ثانية."], ["جملة ثالثة.", "جملة رابعة."]]
    result = add_sentence_overlap(chunks, overlap_sentences=1)
    assert result[1][0] == "جملة ثانية."
    assert result[1][1:] == chunks[1]


def test_overlap_does_not_modify_first_chunk():
    chunks = [["جملة أولى.", "جملة ثانية."], ["جملة ثالثة."]]
    result = add_sentence_overlap(chunks, overlap_sentences=1)
    assert result[0] == chunks[0]


def test_overlap_handles_zero_overlap():
    chunks = [["جملة أولى."], ["جملة ثانية."]]
    result = add_sentence_overlap(chunks, overlap_sentences=0)
    assert result == chunks


def test_overlap_rejects_negative_overlap():
    with pytest.raises(ValueError):
        add_sentence_overlap([["a"], ["b"]], overlap_sentences=-1)


def test_overlap_capped_at_previous_chunk_length():
    chunks = [["جملة وحيدة."], ["جملة ثانية."]]
    result = add_sentence_overlap(chunks, overlap_sentences=5)
    assert result[1] == ["جملة وحيدة.", "جملة ثانية."]


def test_overlap_avoids_duplicating_already_present_sentence():
    chunks = [["جملة أولى.", "جملة مشتركة."], ["جملة مشتركة.", "جملة ثالثة."]]
    result = add_sentence_overlap(chunks, overlap_sentences=1)
    assert result[1].count("جملة مشتركة.") == 1


def test_overlap_empty_chunks_list():
    assert add_sentence_overlap([], overlap_sentences=1) == []


# --- chunk_tafsir_document (metadata + orchestration) -------------------------------


def _sample_document(text: str | None = None) -> TafsirDocument:
    return TafsirDocument(
        book_id=49,
        book_name="Tafsir Ibn Kathir",
        surah_number=2,
        surah_name="Al-Baqarah",
        ayah_from=255,
        ayah_to=255,
        text=text if text is not None else (
            "الله لا إله إلا هو الحي القيوم. لا تأخذه سنة ولا نوم. "
            "له ما في السماوات وما في الأرض. من ذا الذي يشفع عنده إلا بإذنه."
        ),
    )


def test_pipeline_preserves_all_source_metadata():
    document = _sample_document()
    chunks = chunk_tafsir_document(document)
    assert chunks
    for chunk in chunks:
        assert chunk.book_id == document.book_id
        assert chunk.book_name == document.book_name
        assert chunk.surah_number == document.surah_number
        assert chunk.surah_name == document.surah_name
        assert chunk.ayah_from == document.ayah_from
        assert chunk.ayah_to == document.ayah_to


def test_pipeline_generates_stable_chunk_indexes():
    chunks = chunk_tafsir_document(_sample_document())
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_pipeline_generates_non_empty_unique_chunk_ids():
    chunks = chunk_tafsir_document(_sample_document())
    ids = [c.chunk_id for c in chunks]
    assert all(cid for cid in ids)
    assert len(ids) == len(set(ids))
    assert ids[0] == "book-49_surah-2_ayah-255-255_chunk-0"


def test_pipeline_reports_sentence_and_token_counts():
    chunks = chunk_tafsir_document(_sample_document())
    for chunk in chunks:
        assert chunk.sentence_count > 0
        assert chunk.token_count == count_tokens(chunk.text)


def test_pipeline_preserves_original_text_distinct_from_cleaned_text():
    raw = "<p>الله لا إله إلا هو الحي القيوم.</p>\n\n\nلا تأخذه سنة ولا نوم أبدا مطلقا."
    document = _sample_document(text=raw)
    chunks = chunk_tafsir_document(document)
    assert all(chunk.original_text == raw for chunk in chunks)
    assert all("<p>" not in chunk.text for chunk in chunks)


def test_pipeline_empty_document_text_returns_no_chunks():
    document = _sample_document(text="")
    assert chunk_tafsir_document(document) == []


def test_pipeline_respects_custom_config():
    document = _sample_document()
    config = ChunkingConfig(target_tokens=10, max_tokens=20, min_tokens=1, overlap_sentences=0)
    chunks = chunk_tafsir_document(document, config)
    assert len(chunks) > 1
    assert chunks[0].overlap_sentence_count == 0
