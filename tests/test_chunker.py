from ingestion.chunker import chunk_paragraphs, format_ref, parse_entry, split_oversized_paragraph


def test_format_ref_single_ayah():
    assert format_ref("2", "255", "255") == "2:255"


def test_format_ref_range():
    assert format_ref("9", "118", "119") == "9:118-119"


def test_chunk_paragraphs_respects_max_words():
    paragraphs = ["كلمة واحدة اثنان ثلاثة أربعة خمسة"] * 100  # 6 words * 100 = 600 words
    chunks = chunk_paragraphs(paragraphs, max_words=50, overlap_words=10)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 60 for c in chunks)  # allow small overlap growth


def test_chunk_paragraphs_empty_input():
    assert chunk_paragraphs([]) == []


def test_split_oversized_paragraph_uses_sentence_boundaries():
    sentence = "هذه جملة قصيرة. " * 100
    pieces = split_oversized_paragraph(sentence, max_words=20)
    assert len(pieces) > 1
    assert all(len(p.split()) <= 25 for p in pieces)


def test_split_oversized_paragraph_leaves_short_paragraph_untouched():
    short = "فقرة قصيرة جدا"
    assert split_oversized_paragraph(short, max_words=350) == [short]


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
