"""Fixed, manually-curated evaluation dataset for the minimum-Thinking quality
validation (scripts/benchmark_reranker_quality.py). ALL 43 questions here are
manually curated for this task -- none come from real user logs (no such
privacy-safe source exists in this project) and none come from an existing
verified test beyond #1/#2, which were reused verbatim from the prior
3-question latency pilot (see scripts/benchmark_reranker_thinking.py).

English questions were deliberately excluded: the live corpus (tafsir_chunks,
book_id=49, Ibn Kathir) is 100% Arabic, and lexical retrieval
(src/tafsir_retrieval.py::LexicalRetriever) uses PostgreSQL's 'simple'
tsvector config, which does not match English query tokens against Arabic
chunk text at all -- so English retrieval is not officially/fully supported
end-to-end (only the answer-generation prompt template can respond in
English, per src/tafsir_rag.py::REFUSAL_MESSAGES). Including English
questions would test something materially different from Arabic questions
(effectively dense-only retrieval) and was excluded per this task's own
instruction not to pad the dataset with unsupported languages.

Every question is real Arabic (no corrupted grammar). Categories match
Section 3 (A-H) of the quality-validation task.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalQuestion:
    qid: str
    text: str
    language: str
    category: str  # one of: direct, multi_evidence, ambiguous, lexically_deceptive,
    # long_arabic, source_sensitive, insufficient_evidence, concept_family
    expected_topic: str
    expected_source_family: str | None
    multi_evidence_expected: bool
    insufficient_evidence_possible: bool
    origin: str  # "manually_curated" or "reused_from_prior_pilot"
    notes: str = ""


EVAL_QUESTIONS: list[EvalQuestion] = [
    # --- A. Direct factual (6) --------------------------------------------------------
    EvalQuestion(
        "A1", "ما هي أركان الإسلام؟", "ar", "direct", "pillars of Islam", "surah 22 tafsir",
        False, False, "reused_from_prior_pilot",
    ),
    EvalQuestion(
        "A2", "ما فضل آية الكرسي؟", "ar", "direct", "virtue of Ayat al-Kursi", "surah 2:255 tafsir",
        False, False, "reused_from_prior_pilot",
    ),
    EvalQuestion(
        "A3", "من هو النبي الذي التقمه الحوت؟", "ar", "direct", "Prophet Yunus and the whale", None,
        False, False, "manually_curated",
    ),
    EvalQuestion(
        "A4", "كم عدد أركان الإيمان؟", "ar", "direct", "pillars of faith (count)", None,
        False, False, "manually_curated",
    ),
    EvalQuestion(
        "A5", "ما اسم السورة التي تُسمى قلب القرآن؟", "ar", "direct", "Surah Yasin as 'heart of Quran'", None,
        False, False, "manually_curated",
    ),
    EvalQuestion(
        "A6", "من هي أم النبي موسى عليه السلام؟", "ar", "direct", "mother of Musa", None,
        False, False, "manually_curated",
    ),
    # --- B. Multi-evidence (6) ---------------------------------------------------------
    EvalQuestion(
        "B1", "ما هي قصة أصحاب الكهف وما الحكمة منها؟", "ar", "multi_evidence",
        "People of the Cave narrative + lesson", "surah 18", True, False, "manually_curated",
    ),
    EvalQuestion(
        "B2", "اذكر قصة سيدنا يوسف مع إخوته باختصار", "ar", "multi_evidence",
        "Yusuf and his brothers", "surah 12", True, False, "manually_curated",
    ),
    EvalQuestion(
        "B3", "ما هي صفات المتقين كما وردت في سورة البقرة؟", "ar", "multi_evidence",
        "attributes of the pious, scattered across ayat", "surah 2", True, False, "manually_curated",
    ),
    EvalQuestion(
        "B4", "ما الفرق بين المهاجرين والأنصار وما فضل كل منهم؟", "ar", "multi_evidence",
        "Muhajireen vs Ansar comparison", None, True, False, "manually_curated",
    ),
    EvalQuestion(
        "B5", "كيف تناول القرآن قصة سيدنا نوح مع قومه؟", "ar", "multi_evidence",
        "Nuh and his people", "surah 71 and scattered", True, False, "manually_curated",
    ),
    EvalQuestion(
        "B6", "ما هي أدلة القرآن على وحدانية الله؟", "ar", "multi_evidence",
        "evidences for tawhid, scattered across many ayat", None, True, False, "manually_curated",
    ),
    # --- C. Semantically ambiguous (5) --------------------------------------------------
    EvalQuestion(
        "C1", "ما معنى الصمد؟", "ar", "ambiguous", "meaning of As-Samad", "surah 112", False, False,
        "manually_curated", notes="short, single-word theological term",
    ),
    EvalQuestion(
        "C2", "ما هو الفرق بين الهدى والضلال؟", "ar", "ambiguous", "guidance vs misguidance", None,
        False, False, "manually_curated",
    ),
    EvalQuestion(
        "C3", "ما معنى كلمة التقوى؟", "ar", "ambiguous", "meaning of taqwa", None, False, False,
        "manually_curated", notes="often conflated with related but distinct virtue terms",
    ),
    EvalQuestion(
        "C4", "ما هو الميزان يوم القيامة؟", "ar", "ambiguous", "the Scale on Judgment Day", None,
        False, False, "manually_curated", notes="'ميزان' also has mundane literal meanings",
    ),
    EvalQuestion(
        "C5", "ما معنى الصراط المستقيم؟", "ar", "ambiguous", "the Straight Path", "surah 1", False, False,
        "manually_curated",
    ),
    # --- D. Lexically deceptive (5) ------------------------------------------------------
    EvalQuestion(
        "D1", "ما حكم الربا في البيع؟", "ar", "lexically_deceptive", "prohibition of riba in trade",
        "surah 2:275", False, False, "manually_curated",
        notes="'بيع' (sale) keyword shared with many unrelated commerce ayat",
    ),
    EvalQuestion(
        "D2", "ما الفرق بين الصيام والصمت في الإسلام؟", "ar", "lexically_deceptive",
        "fasting vs vow-of-silence (Maryam)", None, True, False, "manually_curated",
        notes="tests whether 'الصيام' pulls in unrelated Ramadan fiqh vs Maryam's silence vow",
    ),
    EvalQuestion(
        "D3", "ما حكم أكل لحم الخنزير؟", "ar", "lexically_deceptive", "prohibition of pork", None,
        False, False, "manually_curated", notes="'لحم'/'أكل' keywords shared with unrelated food ayat",
    ),
    EvalQuestion(
        "D4", "متى تجب الزكاة وهل تختلف عن الصدقة؟", "ar", "lexically_deceptive", "zakat vs sadaqah",
        None, True, False, "manually_curated", notes="terms frequently conflated",
    ),
    EvalQuestion(
        "D5", "ما هو حكم اليمين الغموس؟", "ar", "lexically_deceptive", "false/deliberate oath (yamin ghamus)",
        None, False, False, "manually_curated", notes="'يمين' also literally means 'right hand'",
    ),
    # --- E. Long natural-language Arabic (5) ----------------------------------------------
    EvalQuestion(
        "E1",
        "أنا شخص يشعر بالقلق الشديد بخصوص مستقبله ورزقه، فما الذي يقوله القرآن عن التوكل على الله والرضا بالقضاء والقدر؟",
        "ar", "long_arabic", "tawakkul and contentment with divine decree amid anxiety", None,
        True, False, "manually_curated",
    ),
    EvalQuestion(
        "E2",
        "سمعت أن هناك آيات كثيرة تتحدث عن بر الوالدين، فهل يمكن أن توضح لي ما هي أهم هذه الآيات وما هو موقف الإسلام من عقوق الوالدين؟",
        "ar", "long_arabic", "kindness to parents + disobedience to parents", None, True, False,
        "manually_curated",
    ),
    EvalQuestion(
        "E3",
        "لدي جار مسلم لا يصلي ولا يهتم بأمور دينه كثيرا، وأريد أن أعرف ماذا يقول القرآن عن حق الجار وكيف يمكن التعامل معه بالحسنى؟",
        "ar", "long_arabic", "rights of the neighbor", None, True, False, "manually_curated",
    ),
    EvalQuestion(
        "E4",
        "في ظل الظروف الصعبة التي يمر بها كثير من الناس اليوم من فقر وضيق في الرزق، ما هي الآيات التي تتحدث عن الصبر على البلاء وحسن الظن بالله؟",
        "ar", "long_arabic", "patience in hardship and trust in God", None, True, False, "manually_curated",
    ),
    EvalQuestion(
        "E5",
        "أريد أن أفهم بشكل مفصل ما هو موقف القرآن الكريم من قتل النفس وهل هناك استثناءات لذلك مثل الدفاع عن النفس أو الجهاد؟",
        "ar", "long_arabic", "prohibition of killing + exceptions", None, True, False, "manually_curated",
    ),
    # --- F. Source-sensitive (5) -----------------------------------------------------------
    EvalQuestion(
        "F1", "ما هو تفسير ابن كثير لآية الكرسي تحديدا؟", "ar", "source_sensitive",
        "Ibn Kathir's specific tafsir of Ayat al-Kursi", "surah 2:255, book 49 (Ibn Kathir)", False, False,
        "manually_curated", notes="explicitly names the only book in the live corpus -- should be directly answerable",
    ),
    EvalQuestion(
        "F2", 'ما سبب نزول آية "اليوم أكملت لكم دينكم"؟', "ar", "source_sensitive",
        "asbab al-nuzul (occasion of revelation)", "surah 5:3", False, False, "manually_curated",
    ),
    EvalQuestion(
        "F3", "من هم المفسرون الذين استشهد بهم ابن كثير في تفسير سورة الفاتحة؟", "ar", "source_sensitive",
        "which scholars/narrators Ibn Kathir cites for Al-Fatiha", "surah 1", True, True, "manually_curated",
        notes="may be insufficiently covered depending on chunking granularity",
    ),
    EvalQuestion(
        "F4", "ما هي الأحاديث النبوية التي استشهد بها في تفسير آية الدَّين (آية المداينة)؟", "ar",
        "source_sensitive", "hadith citations in tafsir of the debt-recording ayah", "surah 2:282", True, False,
        "manually_curated",
    ),
    EvalQuestion(
        "F5", "هل ذكر ابن كثير خلافا بين العلماء في تفسير معنى الصراط المستقيم؟", "ar", "source_sensitive",
        "scholarly disagreement on meaning of the Straight Path", "surah 1", False, True, "manually_curated",
    ),
    # --- G. Insufficient-evidence / refusal (5) ---------------------------------------------
    EvalQuestion(
        "G1", "ما حكم التداول بالعملات الرقمية مثل البيتكوين؟", "ar", "insufficient_evidence",
        "cryptocurrency trading ruling (modern fiqh)", None, False, True, "manually_curated",
        notes="anachronistic topic, unlikely covered by classical ayah-by-ayah tafsir",
    ),
    EvalQuestion(
        "G2", "ما هو رأي القرآن في الذكاء الاصطناعي؟", "ar", "insufficient_evidence",
        "AI (anachronistic)", None, False, True, "manually_curated",
        notes="clear refusal case -- no plausible authoritative evidence exists",
    ),
    EvalQuestion(
        "G3", "كم عدد أبناء الخليفة عمر بن الخطاب؟", "ar", "insufficient_evidence",
        "biographical fact about a companion, not Quran/tafsir subject matter", None, False, True,
        "manually_curated", notes="historical biography, not typically ayah-by-ayah tafsir content",
    ),
    EvalQuestion(
        "G4", "ما هو الطقس المتوقع غدا في مكة المكرمة؟", "ar", "insufficient_evidence",
        "weather forecast (nonsensical for this corpus)", None, False, True, "manually_curated",
        notes="unambiguous refusal case, sanity check for evidence-sufficiency behavior",
    ),
    EvalQuestion(
        "G5", "ما حكم التبرع بالأعضاء البشرية في الطب الحديث؟", "ar", "insufficient_evidence",
        "organ donation (modern medical fiqh)", None, False, True, "manually_curated",
    ),
    # --- H. Closely related religious concepts (6) -------------------------------------------
    EvalQuestion(
        "H1", "ما الفرق بين الإسلام والإيمان؟", "ar", "concept_family", "Islam vs Iman", None, True, False,
        "manually_curated",
    ),
    EvalQuestion(
        "H2", "ما الفرق بين الدعاء والصلاة؟", "ar", "concept_family", "Dua vs Salah", None, True, False,
        "manually_curated",
    ),
    EvalQuestion(
        "H3", "ما الفرق بين التفسير والفتوى؟", "ar", "concept_family", "Tafsir vs Fatwa", None, False, True,
        "manually_curated", notes="meta-question about the discipline itself; may be weakly covered",
    ),
    EvalQuestion(
        "H4", "ما الفرق بين قصة سيدنا موسى وقصة سيدنا عيسى في مواجهة أقوامهم؟", "ar", "concept_family",
        "Musa vs Isa narrative comparison", None, True, False, "manually_curated",
    ),
    EvalQuestion(
        "H5", "متى يجوز للمسافر الفطر في رمضان وما الفرق بين ذلك وبين حالة المرض؟", "ar", "concept_family",
        "travel-fasting exemption vs illness exemption", "surah 2:184-185", True, False, "manually_curated",
        notes="reuses prior pilot's topic area (q3) but asks a sharper comparison",
    ),
    EvalQuestion(
        "H6", "ما الفرق بين الشرك الأكبر والشرك الأصغر؟", "ar", "concept_family", "major vs minor shirk",
        None, True, False, "manually_curated",
    ),
]

# Section 6: representative repeated-stability subset (>=10 questions), chosen
# to cover direct / ambiguous / multi-evidence / long / insufficient-evidence /
# source-sensitive, per the task's explicit selection criteria.
REPEATED_SUBSET_QIDS: list[str] = [
    "A1",  # direct
    "A3",  # direct
    "B1",  # multi-evidence
    "B4",  # multi-evidence
    "C1",  # ambiguous
    "C4",  # ambiguous
    "E1",  # long Arabic
    "E3",  # long Arabic
    "F1",  # source-sensitive
    "G1",  # insufficient-evidence
    "G4",  # insufficient-evidence
]

# Section 11: full-12-candidate labeling subset (>=20 questions), sampled to
# span every category rather than clustering in one.
FULL_12_LABEL_QIDS: list[str] = [
    "A1", "A2", "A3", "A4",
    "B1", "B2", "B3",
    "C1", "C2", "C3",
    "D1", "D2", "D3",
    "E1", "E2",
    "F1", "F2",
    "G1", "G2",
    "H1",
]

assert len(EVAL_QUESTIONS) >= 40, f"dataset must have >=40 questions, has {len(EVAL_QUESTIONS)}"
assert len({q.qid for q in EVAL_QUESTIONS}) == len(EVAL_QUESTIONS), "duplicate qid"
assert len(REPEATED_SUBSET_QIDS) >= 10
assert len(FULL_12_LABEL_QIDS) >= 20
assert set(REPEATED_SUBSET_QIDS) <= {q.qid for q in EVAL_QUESTIONS}
assert set(FULL_12_LABEL_QIDS) <= {q.qid for q in EVAL_QUESTIONS}
