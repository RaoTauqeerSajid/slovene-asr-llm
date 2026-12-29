"""Write digits as Slovene words, because the references spell numbers out. Used only for the public ASR models, which prefer
digits. Inflection cannot be recovered this way, so some correct numbers still count as errors."""
import re

from num2words import num2words

NUMBER = re.compile(r"(\d{1,3}(?:\.\d{3})+|\d+)(?:,(\d+))?(\.(?=\s+[a-zčšž]))?\s?(%)?")


def spell_numbers(text: str) -> str:
    def words(m):
        whole, fraction, ordinal, percent = m.groups()
        value = int(whole.replace(".", ""))
        if value >= 10**12:
            out = " ".join(num2words(int(d), lang="sl") for d in str(value))
        elif ordinal and not fraction:
            out = num2words(value, lang="sl", to="ordinal")
        else:
            out = num2words(value, lang="sl")
            if fraction:
                out += " celih " + num2words(int(fraction), lang="sl")
        return f" {out} {'odstotkov ' if percent else ''}"

    return NUMBER.sub(words, text)
