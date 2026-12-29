"""Scoring protocol for the paper. The same function cleans references and system output.

Why each rule exists (sources in ../sources/STANDARDS.md):

1. Event marks are not words. The ASR model writes non-speech events with single symbols, and the ARTUR and GVL
   references write the same events as <...> tags. The model's own model.info gives the mapping:
       ▩ <spn>   □ <nsn>   ▲ <unk>   ◌ <anon>   ◇ <laugh>   ▷ <pause>
   Both notations are removed from both sides before scoring.
2. The references were prepared by lowercasing and deleting ASCII punctuation, so output gets the same treatment.
3. Any other character in the Unicode classes M, S or P becomes a space, as in the Whisper / Open ASR Leaderboard
   normaliser for languages other than English.
4. Tags that belong to a prompt (<izbiraN>, <hipotezaN>, <optionN>, <hypothesisN>) and the probabilities shown in it are answer format, not transcript.
   So is an introduction such as "Pravilni transkript za te hipoteze je:": the text before the first colon is removed if it contains a word that names
   the task (INTRODUCTION). Neither the hypotheses nor the references contain colons.
5. Every utterance is scored. Nothing is dropped, including utterances whose reference holds only event marks.
"""
import re
import string
import unicodedata

from rapidfuzz.distance import Levenshtein

CORPORA = [
    ("ARTUR", "artur/v1.0/nemo/test"),
    ("CV", "commonvoice/v18.0/nemo/clean/all"),
    ("FLEURS", "fleurs/nemo/clean/all"),
    ("GVL", "GVL/v4.2/nemo/all"),
    ("Sofes", "Sofes/v1.0/nemo/all"),
    ("VoxPopuli", "voxpopuli/nemo/clean/all"),
]
DEV = ("ARTUR-dev", "artur/v1.0/nemo/dev_without_utterance_AJO-3114-500056-0202")

SYMBOL_TO_EVENT = {"▩": "<spn>", "□": "<nsn>", "▲": "<unk>", "◌": "<anon>", "◇": "<laugh>", "▷": "<pause>"}
EVENT_TAG = re.compile(r"<(?:spn|nsn|unk|anon|laugh|pause)>")
# "⁇" is what the tokenizer prints for its unknown token.
EVENT_SYMBOL = re.compile("[" + "".join(SYMBOL_TO_EVENT) + "⁇]")
PROMPT_TAG = re.compile(r"(?:izbira|hipoteza|option|hypothesis)\s?(\d{1,3})")
PROBABILITY = re.compile(r'(?:verjetnost|probability)\s*=\s*"?[01][.,]\d+"?|\([01][.,]\d\d\)')  # in the prompts with scores (prompt_texts.py)
INTRODUCTION = re.compile(r"\A[^:]{0,200}?(?:transkript|transkripcij|hipotez|izhod|izbir|izbran|transcript|hypothes|output|option)[^:]{0,200}:(?=\s*\S)", re.I)
_ASCII_PUNCT = str.maketrans("", "", string.punctuation)


def artur_speaker(entry: dict) -> str:
    """The person who speaks in an ARTUR recording: part of the corpus (B, J, N, P) and number, as in the speaker tables of the corpus.

    The speaker codes of the lists start with the task, so one person has several codes (ANO:5051 and ANM:5051 are speaker G5051 of part N)."""
    return re.search(r"/Artur-([BJNP])/", entry["audio_filepath"])[1] + entry["speaker"].split(":")[1]


def clean(text: str) -> str:
    text = EVENT_TAG.sub(" ", text)
    text = EVENT_SYMBOL.sub(" ", text)
    text = unicodedata.normalize("NFKC", text).lower().translate(_ASCII_PUNCT)
    text = "".join(" " if unicodedata.category(c)[0] in "MSP" else c for c in text)
    return " ".join(text.split())


def clean_prompted(text: str) -> str:
    """Cleaning for free-form LLM answers: drop echoed prompt tags and an introduction, then the common rules."""
    return clean(INTRODUCTION.sub(" ", PROMPT_TAG.sub(" ", PROBABILITY.sub(" ", text))))


def map_selection(answer: str, hypotheses: list[str]) -> str:
    """Hypothesis selection must return a member of the list, so map the answer onto it.

    The answer text decides (smallest character edit distance, ties to the better ASR rank: the "closest mapping" of
    Ma et al. 2023). If the model returned only a tag, the tag's number decides. `hypotheses` are already clean.
    """
    text = clean_prompted(answer)
    if not text:
        number = PROMPT_TAG.search(answer)
        index = int(number.group(1)) - 1 if number else 0
        return hypotheses[index] if 0 <= index < len(hypotheses) else hypotheses[0]
    distances = [Levenshtein.distance(text, h) for h in hypotheses]
    return hypotheses[distances.index(min(distances))]


def unbroken(text: str, hypotheses: list[str]) -> str:
    """The rule for broken answers for one utterance (evaluate.guard): an answer with at least twice as many words as the longest of the ten best
    hypotheses is replaced by the first one."""
    return hypotheses[0] if len(text.split()) >= 2 * max(1, *(len(h.split()) for h in hypotheses)) else text


def word_errors(reference: str, hypothesis: str) -> int:
    """Substitutions + deletions + insertions between two cleaned strings."""
    if reference == hypothesis:
        return 0
    return Levenshtein.distance(reference.split(), hypothesis.split())
