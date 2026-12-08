from arabic_rag import text as T


def test_normalize_levels():
    raw = "إِنَّ إِدَارَةَ الجَوْدَةِ"
    assert T.normalize(raw, "none") == raw
    assert "ِ" in T.normalize(raw, "light")
    assert T.normalize(raw, "full") == "ان اداره الجوده"


def test_full_normalization_unifies_letters_and_digits():
    assert T.normalize("أحمد إبراهيم آمنة", "full") == "احمد ابراهيم امنه"
    assert T.normalize("عام ٢٠٢٤", "full") == "عام 2024"
    assert T.normalize("الــجودة", "full") == "الجوده"


def test_normalize_rejects_unknown_level():
    try:
        T.normalize("x", "extreme")
    except ValueError as exc:
        assert "unknown normalization level" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_light_normalization_repairs_presentation_forms():
    shaped = "ﺍﻟﺠﻮﺩﺓ"
    assert "الجودة" == T.normalize(shaped, "light")


def test_tokenize_and_light_stem():
    tokens = T.tokenize("وإدارة الجودة في الجامعة", "full", stem=True)
    assert "اداره" in tokens
    assert "جوده" in tokens
    assert tokens[0] == "اداره"  # conjunction و stripped


def test_split_sentences_keeps_offsets_and_decimals():
    text = "الجملة الأولى. الجملة الثانية 1.5 كيلو؟ الجملة الثالثة!"
    spans = T.split_sentences(text)
    assert len(spans) == 3
    for start, end in spans:
        assert text[start:end].strip()
    assert "1.5" in text[spans[1][0]:spans[1][1]]


def test_char_ngrams_are_stable():
    assert T.char_ngrams("إدارة", 3) == T.char_ngrams("ادارة", 3)
    assert len(T.char_ngrams("الجودة", 3)) > 0


def test_is_heading():
    assert T.is_heading("إدارة الجودة")
    assert not T.is_heading("هذه جملة كاملة تنتهي بنقطة.")
    assert not T.is_heading("x" * 100)
