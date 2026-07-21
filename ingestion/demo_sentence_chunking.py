"""Local demonstration of the sentence-first chunking baseline
(ingestion/sentence_chunker.py). No cloud service, database, or network access --
safe to run anywhere Python is installed.

Run with:
    python -m ingestion.demo_sentence_chunking
"""

import json
from dataclasses import asdict

from ingestion.sentence_chunker import ChunkingConfig, TafsirDocument, chunk_tafsir_document

SAMPLE_TAFSIR_TEXT = """
<p>قال تعالى : ( { الله لا إله إلا هو الحي القيوم لا تأخذه سنة ولا نوم } ) .</p>

هذه الآية تسمى آية الكرسي ، وهي أعظم آية في كتاب الله عز وجل ، كما ثبت ذلك في
الصحيح عن رسول الله صلى الله عليه وسلم . قال : ( لكل شيء سنام ، وسنام القرآن سورة
البقرة ، وفيها آية هي سيدة آي القرآن : آية الكرسي ) .

فقوله تعالى : ( الله لا إله إلا هو ) إخبار بأنه المتفرد بالإلهية لجميع الخلائق ،
لا يستحق العبادة أحد سواه . ( الحي القيوم ) أي : الحي في نفسه الذي لا يموت أبدا ،
القيوم أي : القائم على كل شيء بذاته ، وكل شيء قائم به .

فصل في فضل آية الكرسي

ثبت في الحديث الصحيح عن أبي هريرة رضي الله عنه أن رسول الله صلى الله عليه وسلم
وكله بحفظ زكاة رمضان ، فأتاه آت فجعل يحثو من الطعام ، فأخذه فقال : لأرفعنك إلى
رسول الله صلى الله عليه وسلم . قال : إني محتاج وعلي عيال وبي حاجة شديدة . قال :
فخليت عنه . فأصبحت فقال النبي صلى الله عليه وسلم : يا أبا هريرة ، ما فعل أسيرك
البارحة ؟ قال : يا رسول الله ، شكا حاجة شديدة وعيالا ، فرحمته فخليت سبيله . قال :
أما إنه قد كذبك وسيعود . فعرفت أنه سيعود لقول رسول الله صلى الله عليه وسلم أنه
سيعود ، فرصدته ، فجاء يحثو من الطعام ، فأخذته ، فقلت : لأرفعنك إلى رسول الله .
قال : دعني فإني محتاج وعلي عيال ، لا أعود . فرحمته فخليت سبيله . فأصبحت فقال لي
رسول الله صلى الله عليه وسلم : يا أبا هريرة ، ما فعل أسيرك ؟ قلت : يا رسول الله ،
شكا حاجة شديدة وعيالا فرحمته فخليت سبيله . قال : أما إنه قد كذبك وسيعود . فرصدته
الثالثة ، فجاء يحثو من الطعام ، فأخذته فقلت : لأرفعنك إلى رسول الله ، وهذا آخر
ثلاث مرات أنك تزعم لا تعود ، ثم تعود . قال : دعني أعلمك كلمات ينفعك الله بها .
قلت : ما هن ؟ قال : إذا أويت إلى فراشك فاقرأ آية الكرسي : ( الله لا إله إلا هو
الحي القيوم ) حتى تختم الآية ، فإنك لن يزال عليك من الله حافظ ، ولا يقربك شيطان
حتى تصبح . فخليت سبيله .

فقال النبي صلى الله عليه وسلم : أما إنه صدقك وهو كذوب ، تعلم من تخاطب منذ ثلاث
ليال يا أبا هريرة ؟ قال : لا . قال : ذاك شيطان .
""".strip()


def build_sample_document() -> TafsirDocument:
    return TafsirDocument(
        book_id=49,
        book_name="تفسير ابن كثير",
        surah_number=2,
        surah_name="البقرة",
        ayah_from=255,
        ayah_to=255,
        text=SAMPLE_TAFSIR_TEXT,
    )


def main() -> None:
    document = build_sample_document()
    config = ChunkingConfig()  # defaults: target=400, max=600, min=150 tokens, overlap=1 sentence
    chunks = chunk_tafsir_document(document, config)

    print(f"Source: {document.book_name} — surah {document.surah_number} ({document.surah_name}), "
          f"ayah {document.ayah_from}-{document.ayah_to}")
    print(f"Generated {len(chunks)} chunk(s)\n")

    for chunk in chunks:
        print(f"--- chunk {chunk.chunk_index} ---")
        print(f"chunk_id: {chunk.chunk_id}")
        print(f"token_count: {chunk.token_count} | sentence_count: {chunk.sentence_count} | "
              f"overlap_sentence_count: {chunk.overlap_sentence_count}")
        print(f"text: {chunk.text[:200]}{'...' if len(chunk.text) > 200 else ''}")
        print()

    out_path = "ingestion/raw/demo_sentence_chunks.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in chunks], f, ensure_ascii=False, indent=2)
    print(f"Full chunk records saved -> {out_path}")


if __name__ == "__main__":
    main()
