"""Tests run both the comparison preprocessor and the unchanged base ITN."""

import sys
import unicodedata
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from edge_recheck.itn import normalize
from edge_recheck.itn_west import prepare


def tokens(text, lang="en"):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    return normalize(prepare(text, lang), lang)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("a hundred meters away", "100 meters away"),
        ("a hundred and twenty-five dollars", "$125"),
        ("USD 400,000", "four hundred thousand dollars"),
        ("$3.25 million", "three point two five million dollars"),
        ("one hundred and two point five million", "102500000"),
        ("$5 million", "five million dollars"),
        ("$25.05", "twenty five dollars and five cents"),
        ("a thousand and one", "1001"),
        ("January twentieth, two thousand nine", "January 20th, 2009"),
        ("January 20, two thousand nine", "2009-01-20"),
        ("December sixteenth", "December 16"),
        ("March fifteen", "March 15th"),
        ("March twenty-one", "March 21st"),
        ("January twenty first, two thousand nine", "2009-01-21"),
        ("March fifth, twenty twenty-six", "2026-03-05"),
        ("March twenty-first, twenty twenty-six", "March 21st, 2026"),
        ("December sixteenth", "December 16th"),
        ("the seventh", "the 7th"),
        ("twenty-third", "23rd"),
        ("twelfth", "12th"),
        ("fiftieth", "50th"),
        ("At ten fifteen a.m.", "at 10:15 AM"),
        ("Nine oh five p.m.", "9:05 PM"),
        ("twelve twenty-four PM", "12:24 p.m."),
        ("three pm", "03:00 PM"),
        ("twenty, nineteen", "20, 19"),
        ("and twenty, nineteen", "and 20, 19"),
        ("one hundred, and twenty five", "125"),
        ("four, three, two, one", "4, 3, 2, 1"),
        ("minus two point zero five percent", "-2.05%"),
        ("Three hundred and fifty dollars", "$350"),
    ],
)
def test_english(text, expected):
    assert tokens(text) == tokens(expected)


@pytest.mark.parametrize(
    "lang,spoken,written",
    [
        ("de", "dreiundzwanzig Prozent", "23%"),
        ("de", "fünfunddreißig Komma zwei", "35,2"),
        ("es", "treinta y cinco coma cero dos por ciento", "35,02%"),
        ("es", "veintiséis euros", "26€"),
        ("it", "ventitré per cento", "23%"),
        ("it", "trentotto virgola sette", "38,7"),
        ("pt", "trinta e cinco vírgula dois", "35,2"),
        ("ru", "двадцать пять процентов", "25%"),
        ("ru", "двадцать пять запятая пять", "25,5"),
        ("fr", "quatre-vingt-dix-neuf pour cent", "99%"),
        ("fr", "soixante et onze", "71"),
        ("fr", "vingt et un euros", "21€"),
        ("fr", "trois virgule cinq", "3,5"),
        ("ar", "ثلاثة وعشرون في المئة", "٢٣%"),
        ("ar", "عشرون بالمائة", "20%"),
        ("ar", "اثني عشر", "12"),
        ("ar", "ثلاثة فاصلة خمسة", "3.5"),
    ],
)
def test_local_numbers(lang, spoken, written):
    assert tokens(spoken, lang) == tokens(written, lang)


@pytest.mark.parametrize(
    "left,right",
    [
        ("January twentieth, two thousand nine", "January 20th, 2019"),
        ("twenty, nineteen", "2019"),
        ("December sixteenth", "December sixty"),
        ("the seventh", "the seven"),
        ("one second", "1 2nd"),
        ("ten fifteen a.m.", "10:15 PM"),
        ("nine oh five p.m.", "9:50 PM"),
        ("six zero nine", "609"),
        ("sixty-six nine", "669"),
        ("4, 3, 2, 1", "4321"),
        ("007", "7"),
        ("$400,000", "four hundred"),
        ("five million dollars", "5"),
        ("two point five million", "25 million"),
        ("3.25 million dollars", "3250000 euros"),
        ("5 percent", "5"),
        ("minus six", "six"),
        ("G3", "J3"),
        ("5, 4, 3, 2, 1", "4, 3, 2, 1"),
    ],
)
def test_unequal(left, right):
    assert tokens(left) != tokens(right)
