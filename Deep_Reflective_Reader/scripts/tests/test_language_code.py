from language.language_code import LanguageCodeResolver


def test_normalizes_chinese_region_code():
    assert LanguageCodeResolver.resolve(" ZH_TW ").value == "zh"
