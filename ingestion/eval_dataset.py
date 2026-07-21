"""A small, local, SYNTHETIC evaluation corpus for retrieval-quality
comparisons (ingestion/evaluate_retrieval.py).

IMPORTANT: the paragraphs below are original short teaching-style summaries
written for this evaluation set — they are NOT verbatim excerpts from any real
tafsir book, and book_id=900 / book_name below is a placeholder, not a real
ingested source. Do not confuse this with book_id=49 (تفسير ابن كثير, ingested
by ingestion/ingest_sample_tafsir.py and ingestion/tafsir_ingestion.py from the
real fetched corpus in ingestion/raw/). The surah/ayah tags are real,
well-known verses associated with each topic, used only to give the synthetic
paragraph a plausible-looking source anchor for exercising metadata filters —
they are not a claim that the paragraph text quotes that verse's tafsir.

Each topic is a single TafsirDocument short enough to reliably chunk into ONE
chunk under the baseline chunker's default ChunkingConfig (target_tokens=400,
max_tokens=600) — evaluate_retrieval.py derives each topic's "relevant"
chunk_id(s) by actually running the chunker rather than hardcoding IDs, so
this stays correct even if that assumption ever changes.
"""

from dataclasses import dataclass

from ingestion.sentence_chunker import TafsirDocument

EVAL_BOOK_ID = 900
EVAL_BOOK_NAME = "مجموعة تقييم الاسترجاع (نصوص اصطناعية للتطوير المحلي فقط)"


@dataclass(frozen=True)
class EvalTopic:
    key: str
    document: TafsirDocument
    queries: list[str]


EVAL_TOPICS: list[EvalTopic] = [
    EvalTopic(
        key="prayer",
        document=TafsirDocument(
            book_id=EVAL_BOOK_ID, book_name=EVAL_BOOK_NAME, surah_number=2, surah_name="البقرة",
            ayah_from=238, ayah_to=238,
            text=(
                "الصلاة عمود الدين، فرضها الله على المسلمين خمس مرات في اليوم والليلة، "
                "وهي الركن الثاني من أركان الإسلام بعد الشهادتين. من أقام الصلاة في وقتها "
                "بخشوع فقد أدى حق الله عليه، ومن ضيّعها فقد عرّض نفسه للوعيد الشديد. "
                "الصلاة صلة مباشرة بين العبد وربه، وهي أول ما يحاسب عليه العبد يوم القيامة."
            ),
        ),
        queries=["ما هو حكم الصلاة في الإسلام؟", "متى تجب الصلوات الخمس على المسلم؟"],
    ),
    EvalTopic(
        key="zakat",
        document=TafsirDocument(
            book_id=EVAL_BOOK_ID, book_name=EVAL_BOOK_NAME, surah_number=2, surah_name="البقرة",
            ayah_from=43, ayah_to=43,
            text=(
                "الزكاة ركن من أركان الإسلام الخمسة، وهي حق معلوم في مال الأغنياء يُصرف "
                "لثمانية أصناف ذكرهم الله في كتابه، منهم الفقراء والمساكين والغارمون وابن "
                "السبيل. تجب الزكاة على من ملك نصاباً معيناً من المال وحال عليه الحول، وهي "
                "تطهر المال من الشح وتزكي نفس صاحبها. من منع الزكاة توعده الله بعذاب أليم "
                "يوم القيامة."
            ),
        ),
        queries=["من هم مستحقو الزكاة؟", "ما هي شروط وجوب الزكاة على المال؟"],
    ),
    EvalTopic(
        key="fasting",
        document=TafsirDocument(
            book_id=EVAL_BOOK_ID, book_name=EVAL_BOOK_NAME, surah_number=2, surah_name="البقرة",
            ayah_from=183, ayah_to=183,
            text=(
                "الصيام ركن من أركان الإسلام، وهو الإمساك عن الطعام والشراب وسائر المفطرات "
                "من طلوع الفجر إلى غروب الشمس بنية التقرب إلى الله. فُرض صيام شهر رمضان على "
                "كل مسلم بالغ عاقل قادر، وقد شُرع ليحصل به التقوى، كما أخبر الله في كتابه. "
                "للصائم فرحتان: فرحة عند فطره، وفرحة عند لقاء ربه."
            ),
        ),
        queries=["ما حكم صيام شهر رمضان؟", "ما هي فرحتا الصائم؟"],
    ),
    EvalTopic(
        key="hajj",
        document=TafsirDocument(
            book_id=EVAL_BOOK_ID, book_name=EVAL_BOOK_NAME, surah_number=3, surah_name="آل عمران",
            ayah_from=97, ayah_to=97,
            text=(
                "الحج ركن من أركان الإسلام، وهو قصد بيت الله الحرام لأداء مناسك مخصوصة في "
                "أشهر معلومة، ويجب مرة واحدة في العمر على من استطاع إليه سبيلاً بالمال "
                "والبدن. من حج فلم يرفث ولم يفسق رجع من ذنوبه كيوم ولدته أمه، كما جاء في "
                "الحديث الشريف. الحج مؤتمر إسلامي عظيم يجتمع فيه المسلمون من كل مكان."
            ),
        ),
        queries=["ما هو حكم الحج وشروطه؟"],
    ),
    EvalTopic(
        key="patience",
        document=TafsirDocument(
            book_id=EVAL_BOOK_ID, book_name=EVAL_BOOK_NAME, surah_number=2, surah_name="البقرة",
            ayah_from=153, ayah_to=153,
            text=(
                "الصبر خُلق عظيم أمر الله به عباده، وهو حبس النفس عن الجزع عند المصائب وعن "
                "المعصية وعلى الطاعة. أخبر الله أنه مع الصابرين بالنصر والتأييد، ووعدهم "
                "أجراً بغير حساب. من صبر على البلاء واحتسب عند الله كان ذلك سبباً لرفعة "
                "درجته ومحو سيئاته."
            ),
        ),
        queries=["كيف يتعامل المسلم مع المصائب بالصبر؟"],
    ),
    EvalTopic(
        key="parents",
        document=TafsirDocument(
            book_id=EVAL_BOOK_ID, book_name=EVAL_BOOK_NAME, surah_number=17, surah_name="الإسراء",
            ayah_from=23, ayah_to=23,
            text=(
                "بر الوالدين من أعظم القربات إلى الله بعد التوحيد وإقام الصلاة، وقد قرن الله "
                "طاعتهما بعبادته في غير موضع من كتابه. أمر الله عباده بخفض الجناح لهما رحمة "
                "ورقة، ونهى عن أدنى صيغ الأذى ولو بكلمة تأفف. عقوق الوالدين من أكبر الكبائر "
                "التي حذر منها النبي صلى الله عليه وسلم."
            ),
        ),
        queries=["ما فضل بر الوالدين في الإسلام؟", "ما حكم عقوق الوالدين؟"],
    ),
    EvalTopic(
        key="honesty",
        document=TafsirDocument(
            book_id=EVAL_BOOK_ID, book_name=EVAL_BOOK_NAME, surah_number=9, surah_name="التوبة",
            ayah_from=119, ayah_to=119,
            text=(
                "الصدق خُلق يجمع بين صدق القول وصدق الفعل، وهو من أعظم أسباب النجاة يوم "
                "القيامة. أمر الله المؤمنين أن يكونوا مع الصادقين، لأن الصدق يهدي إلى البر "
                "والبر يهدي إلى الجنة. أما الكذب فهو من صفات المنافقين، وهو يهدي إلى الفجور "
                "والفجور يهدي إلى النار."
            ),
        ),
        queries=["لماذا يأمر الإسلام بالصدق؟"],
    ),
    EvalTopic(
        key="repentance",
        document=TafsirDocument(
            book_id=EVAL_BOOK_ID, book_name=EVAL_BOOK_NAME, surah_number=39, surah_name="الزمر",
            ayah_from=53, ayah_to=53,
            text=(
                "التوبة رجوع العبد إلى ربه بالندم على الذنب والإقلاع عنه والعزم على عدم "
                "العودة إليه. باب التوبة مفتوح لكل عبد ما لم تطلع الشمس من مغربها أو تبلغ "
                "الروح الحلقوم. أخبر الله عباده ألا يقنطوا من رحمته مهما كثرت ذنوبهم، فهو "
                "الغفور الرحيم يقبل توبة عباده ويعفو عن السيئات."
            ),
        ),
        queries=["متى تُقبل توبة العبد؟"],
    ),
    EvalTopic(
        key="ayat_al_kursi",
        document=TafsirDocument(
            book_id=EVAL_BOOK_ID, book_name=EVAL_BOOK_NAME, surah_number=2, surah_name="البقرة",
            ayah_from=255, ayah_to=255,
            text=(
                "آية الكرسي أعظم آية في كتاب الله، وقد ورد في فضلها أحاديث كثيرة عن النبي "
                "صلى الله عليه وسلم. من قرأها دبر كل صلاة أو عند النوم كانت له حرزاً وحفظاً "
                "بإذن الله من الشيطان حتى يصبح. تضمنت الآية إثبات وحدانية الله وكمال حياته "
                "وقيوميته وسعة علمه وعظمة ملكه."
            ),
        ),
        queries=["ما فضل قراءة آية الكرسي؟"],
    ),
    EvalTopic(
        key="justice",
        document=TafsirDocument(
            book_id=EVAL_BOOK_ID, book_name=EVAL_BOOK_NAME, surah_number=16, surah_name="النحل",
            ayah_from=90, ayah_to=90,
            text=(
                "العدل أساس الملك وقوام الحياة، وقد أمر الله به في كل شؤون الحياة من الحكم "
                "بين الناس إلى المعاملات والأقوال. أمر الله عباده بالعدل حتى مع من يكرهونه، "
                "فلا يحملنّهم بغض قوم على ترك العدل معهم. الظلم ظلمات يوم القيامة، وقد حرّمه "
                "الله على نفسه وجعله محرماً بين عباده."
            ),
        ),
        queries=["ما حكم العدل في الإسلام حتى مع من نكرههم؟"],
    ),
]
