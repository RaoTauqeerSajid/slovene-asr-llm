"""The published spoken corpus Gos 2.0 (http://hdl.handle.net/11356/1771, Gos.TEI.zip, CC BY-SA 4.0) as text for the overlap search.

Gos 2.0 contains all lectures of Gos VideoLectures 4.2 and a selection of the ARTUR recordings, so it holds many of our test sentences. It is a part
of metaFida 1.0, but the copy of metaFida in the text collection has only a third of its words, in a transcription that follows the pronunciation.
Written here are both published transcriptions (pronunciation-based and standardised), each with and without hesitations such as "eee", because the
references of the test sets differ in this. One JSON line per recording, one line of text per utterance.

A word that is one word in one transcription and several in the other is nested in the XML: <w>ane<w norm="a"/><w norm="ne"/></w> (spoken "ane",
standard "a ne") or <w norm="nevem"><w>ne</w><w>vem</w></w>. Only the outer element is one entry.

Usage: gos2_text.py        reads work/gos2/Gos.TEI.zip, writes work/gos2/gos2_*.jsonl
Then:  tools/overlap work/refs.tsv 4 results/overlap/overlap_gos2.tsv work/gos2/gos2_*.jsonl"""
import collections
import json
import zipfile
from pathlib import Path

from lxml import etree

HERE = Path(__file__).resolve().parents[1] / "work/gos2"
TEI = "{http://www.tei-c.org/ns/1.0}"
FORMS = {"pronunciation": (0, True), "pronunciation_nofill": (0, False), "standard": (1, True), "standard_nofill": (1, False)}  # which word, fillers kept


def words(utterance):
    """(pronunciation, standard form, is a filler) for every outer word element."""
    text = lambda e: (e.text or "").strip()  # noqa: E731
    for w in utterance.iter(TEI + "w"):
        if w.getparent().tag == TEI + "w":
            continue
        inner = w.findall(TEI + "w")
        filler = any(x.get("function") == "filler" for x in (w, *inner))
        if not inner:
            kind, spoken, standard = "one to one", text(w), w.get("norm") or text(w)
        elif w.get("norm"):
            kind, spoken, standard = "several spoken words, one standard word", " ".join(map(text, inner)), w.get("norm")
        else:
            kind, spoken, standard = "one spoken word, several standard words", text(w) or " ".join(map(text, inner)), " ".join(x.get("norm") or text(x) for x in inner)
        kinds[kind] += 1
        yield spoken, standard, filler


if __name__ == "__main__":
    files = {k: open(HERE / f"gos2_{k}.jsonl", "w", encoding="utf-8") for k in FORMS}
    size, kinds = collections.Counter(), collections.Counter()
    with zipfile.ZipFile(HERE / "Gos.TEI.zip") as z:
        for name in sorted(z.namelist()):
            part = name.split("/")
            if len(part) != 3 or part[1] == "schema" or not name.endswith(".xml"):
                continue
            utterances = [list(words(u)) for u in etree.fromstring(z.read(name)).iter(TEI + "u")]
            size[part[1]] += sum(map(len, utterances))
            for k, (which, fillers) in FORMS.items():
                text = "\n".join(" ".join(w[which] for w in u if fillers or not w[2]) for u in utterances)
                files[k].write(json.dumps({"id": part[2][:-4], "text": text}, ensure_ascii=False) + "\n")
    print(dict(size), "together", sum(size.values()), "words (published: 2,462,368)")
    print(dict(kinds))
