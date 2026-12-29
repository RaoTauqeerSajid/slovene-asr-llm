"""Variants of the four prompts: in English (+en), with the probability of every hypothesis (+scores), or both (+en+scores).

The Slovene prompts of the study come from the classes in ../slollmasr/prompting; the texts below repeat them word for word, so that the only
difference is the added sentence and the probabilities (test: prompt_texts.py). The English versions are the translations of Appendix A and also
say that the recording is in Slovene. The probability is the score of the first pass, normalised over the listed hypotheses.

Usage in prompt_vllm.py: build("one-shot-gec+en+scores", hypotheses, scores)        returns the messages of the dialogue"""
import math

# The two examples of the study (../slollmasr/prompting/examples.py). The first is an utterance of the ARTUR development set; its probabilities are
# those of our recogniser. The second was made up, and so were its probabilities.
REAL = (["razmere pa me niso dale dihati", "razmere pa mi niso dale dihati", "razmere pa memi niso dale dihati", "razmere pa me niso dale diati", "razmere pa mime niso dale dihati",
         "razmere pa mi niso dale diati", "razmere pa me niso dale nihhati", "razmere me niso dale dihati", "razmere pa  niso dale dihati", "razmere pa me niso dale dihajati"],
        [0.73, 0.27, 0, 0, 0, 0, 0, 0, 0, 0], "razmere pa mi niso dale dihati")
MADE_UP = (["otrok je hotel plesati na stol", "otrok je hotel plezati na stol", "otrok ne hotel plezati na stol", "otrok ne hotel plesati na stol", "otrok je kotel plesati na stol",
            "otrok ne kotel plezati na stol", "otrok je kotel plezati na stol", "otrok ne hotel plesati na stolp", "otrok je kotel plezati na stolp"],
           [0.46, 0.31, 0.08, 0.05, 0.04, 0.03, 0.02, 0.01, 0], "otrok je hotel plezati na stol")

SL = dict(
    tag="hipoteza", option="izbira", probability="verjetnost", comma=",",
    scores=" Pri vsaki hipotezi je navedena tudi njena verjetnost po oceni sistema ASR (vsota verjetnosti navedenih hipotez je 1).",
    zero=("Izvedi popravljanje napak na najboljših {n} izhodih, ki jih je generiral sistem za samodejno razpoznavanje govora (ASR). "
          "Hipoteze, navedene po vrstnem redu glede na njihovo posteriorno verjetnost iz sistema ASR, so naslednje:{scores}\n\n{list}\n\n"
          "Prosim, izpiši le popravljen najboljši transkript danega govora, brez dodatnih razlag ali besed."),
    one=("Izvedi popravljanje napak na najboljših {n} izhodih, ki jih je generiral sistem za samodejno razpoznavanje govora (ASR). "
         "Hipoteze so navedene po vrstnem redu glede na njihovo posteriorno verjetnost iz sistema ASR.{scores} "
         "Prosim, izpiši le popravljen najboljši transkript danega govora, brez dodatnih razlag ali besed. Tukaj je primer naloge:\n\n{real}\n\n"
         "Tvoj izhod: {truth}\n\nProsim, zgleduj se po zgornjem primeru. Prosim, začni:\n\n{list}"),
    selection=("Kot jezikovni model izvedi ponovno ocenjevanje najboljših {n} izhodov, ki jih je generiral sistem za samodejno razpoznavanje govora (ASR). "
               "Hipoteze, navedene po vrstnem redu glede na njihovo posteriorno verjetnost iz sistema ASR, so naslednje:{scores}\n\n{list}\n\n"
               "Prosim, izpiši le izbrano najboljšo hipotezo iz sistema ASR, brez dodatnih razlag ali besed."),
    task=["Ali veš, kaj je razpoznavanje govora?",
          "Da, vem, kaj je razpoznavanje govora. Razpoznavanje govora, znano tudi kot avtomatsko razpoznavanje govora (angl. Automatic Speech Recognition) je postopek pretvorbe govorjenega jezika v besedilo. "
          "Ta tehnologija vključuje uporabo algoritmov in modelov strojnega učenja za analizo in transkripcijo akustičnih značilk izgovorjenih besed in povedi. "
          "Razpoznavanje govora se uporablja na različnih področjih, kot so govorni pomočniki, avtomatizirani telefonski sistemi in storitve transkripcije.",
          "Ali veš, kaj je ponovno ocenjevanje (angl. rescoring) z jezikovnim modelom v razpoznavanju govora?",
          "Da, vem, kaj je ponovno ocenjevanje z jezikovnim modelom v razpoznavanju govora. Ponovno ocenjevanje z jezikovnim modelom je tehnika, ki se uporablja za izboljšanje natančnosti sistemov za razpoznavanje govora. "
          "Vključuje uporabo ločenega jezikovnega modela za oceno verjetnosti danega seznama hipotez. Ta ločeni model je običajno bolj kompleksen in zmogljiv kot osnovni jezikovni model, uporabljen za transkripcijo, "
          "in se uporablja za ponovno ocenjevanje transkripta na podlagi verjetnosti, da se besede pojavijo v danem kontekstu. Postopek ponovnega ocenjevanja vključuje posredovanje izhoda začetnega jezikovnega modela, ki "
          "običajno temelji na statističnih metodah, kot so skriti Markovovi modeli, bolj naprednemu jezikovnemu modelu, kot je na primer jezikovni model, ki temelji na nevronskih mrežah, da se ustvari natančnejši transkript. "
          "To dosežemo s ponovnim razvrščanjem danih hipotez na podlagi verjetnosti, podanih s strani naprednejšega jezikovnega modela. Ponovno ocenjevanje z jezikovnim modelom dokazano izboljša natančnost sistemov za "
          "razpoznavanje govora, zlasti v hrupnih ali zahtevnih okoljih, kjer začetni jezikovni model morda ne deluje dobro.",
          "Ali lahko podaš primer ponovnega ocenjevanja {n} najboljših hipotez z jezikovnim modelom?",
          "Seveda, tukaj je primer ponovnega ocenjavanja {n} najboljših hipotez z jezikovnim modelom:\n{made_up}\nPo ponovnem ocenjevanju mislim, da bi moral pravilni transkript tega govora biti: {made_up_truth} ",
          "Odlično si se odrezal! Zdaj ti bom dal en resničen primer. {n} najboljših hipotez je:\n{real}\nPričakujem, da je tvoj izhod: {truth}\n"
          "Z uporabo tega primera prosim podaj pravilni transkript za naslednjih {n} hipotez:{scores}\n{list}\nProsim, izpiši le transkript, brez dodatnih razlag ali besed."])
EN = dict(
    tag="hypothesis", option="option", probability="probability", comma=".",
    scores=" The probability of each hypothesis according to the ASR system is also given (the probabilities of the listed hypotheses add up to 1).",
    zero=("Perform error correction on the top {n} outputs generated by an automatic speech recognition (ASR) system for a recording in Slovene. "
          "The hypotheses, listed in order of their ASR posterior probability, are as follows:{scores}\n\n{list}\n\n"
          "Please output only the corrected best transcript of the given speech, without additional explanations or words."),
    one=("Perform error correction on the top {n} outputs generated by an automatic speech recognition (ASR) system for a recording in Slovene. "
         "The hypotheses are listed in order of their ASR posterior probability.{scores} "
         "Please output only the corrected best transcript of the given speech, without additional explanations or words. Here is an example of the task:\n\n{real}\n\n"
         "Your output: {truth}\n\nPlease follow the example above. Please start:\n\n{list}"),
    selection=("As a language model, rescore the top {n} outputs generated by an automatic speech recognition (ASR) system for a recording in Slovene. "
               "The hypotheses, listed in order of their ASR posterior probability, are as follows:{scores}\n\n{list}\n\n"
               "Please output only the selected best hypothesis from the ASR system, without additional explanations or words."),
    task=["Do you know what speech recognition is?",
          "Yes, I know what speech recognition is. Speech recognition, also known as automatic speech recognition (ASR), is the process of converting spoken language into text. "
          "This technology uses algorithms and machine learning models to analyse and transcribe the acoustic features of spoken words and sentences. "
          "Speech recognition is used in various areas, such as voice assistants, automated telephone systems and transcription services.",
          "Do you know what rescoring with a language model is in speech recognition?",
          "Yes, I know what rescoring with a language model is in speech recognition. Rescoring with a language model is a technique that is used to improve the accuracy of speech recognition systems. "
          "It involves the use of a separate language model to estimate the probability of a given list of hypotheses. This separate model is usually more complex and powerful than the basic language model used for the transcription, "
          "and it is used to rescore the transcript based on the probability that the words occur in the given context. The rescoring process involves passing the output of the initial language model, which "
          "is usually based on statistical methods such as hidden Markov models, to a more advanced language model, for example one based on neural networks, to create a more accurate transcript. "
          "This is achieved by ranking the given hypotheses again according to the probabilities given by the more advanced language model. Rescoring with a language model has been shown to improve the accuracy of "
          "speech recognition systems, especially in noisy or difficult environments, where the initial language model may not work well.",
          "Can you give an example of rescoring the top {n} hypotheses with a language model?",
          "Of course, here is an example of rescoring the top {n} hypotheses in Slovene with a language model:\n{made_up}\nAfter rescoring, I think that the correct transcript of this speech should be: {made_up_truth} ",
          "Well done! Now I will give you a real example. The top {n} hypotheses are:\n{real}\nI expect your output to be: {truth}\n"
          "Using this example, please give the correct transcript for the following {n} hypotheses:{scores}\n{list}\nPlease output only the transcript, without additional explanations or words."])


def build(method, hypotheses, scores):
    """Messages of the dialogue for one utterance. scores: first-pass scores (natural logarithm), in the order of the hypotheses."""
    kind, *options = method.split("+")
    t, given, n = EN if "en" in options else SL, "scores" in options, len(hypotheses)
    assert set(options) <= {"en", "scores"}
    top = max(scores)
    p = [math.exp(s - top) for s in scores]
    p = [x / sum(p) for x in p]
    number = lambda x: f"{x:.2f}".replace(".", t["comma"])  # noqa: E731

    def tagged(name, texts, values):
        return "\n".join(f"<{name}{i}" + (f' {t["probability"]}="{number(v)}"' if given else "") + f"> {h} </{name}{i}>" for i, (h, v) in enumerate(zip(texts, values), 1))

    def numbered(texts, values):
        return "\n".join(f"   {i}. {h}" + (f" ({number(v)})" if given else "") for i, (h, v) in enumerate(zip(texts, values), 1))

    added = t["scores"] if given else ""
    if kind == "task-activating-gec":
        fields = dict(n=n, scores=added, made_up=numbered(MADE_UP[0][:n], MADE_UP[1]), made_up_truth=MADE_UP[2], real=numbered(REAL[0][:n], REAL[1]), truth=REAL[2], list=numbered(hypotheses, p))
        return [dict(role=("user", "assistant")[i % 2], content=x.format(**fields)) for i, x in enumerate(t["task"])]
    name = t["option"] if kind == "selection" else t["tag"]
    text = t[{"zero-shot-gec": "zero", "one-shot-gec": "one", "selection": "selection"}[kind]]
    return [dict(role="user", content=text.format(n=n, scores=added, list=tagged(name, hypotheses, p), real=tagged(name, REAL[0][:n], REAL[1]), truth=REAL[2]))]


if __name__ == "__main__":  # the Slovene texts without additions must be the prompts of the study
    import sys
    import types
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "slollmasr"))
    for name, item in (("torch_datasets", None), ("torch_datasets.hypotheses_dataset", "HypothesesDataset"), ("prompting.build_chats", "build_prompt_dataset"), ("prompting.prompter", "Prompter")):
        sys.modules[name] = types.ModuleType(name)
        if item:
            setattr(sys.modules[name], item, object)
    from prompting.gec.one_shot.one_shot_gec import OneShotGec
    from prompting.gec.task_activating.task_activating_gec import TaskActivatingGec
    from prompting.gec.zero_shot.zero_shot_gec import ZeroShotGec
    from prompting.selection.zero_shot.zero_shot_selection import ZeroShotSelection

    lists = [["ena hipoteza"], ["prva hipoteza", "druga hipoteza", "tretja hipoteza"], [f"hipoteza številka {i}" for i in range(10)]]
    for kind, cls in {"zero-shot-gec": ZeroShotGec, "one-shot-gec": OneShotGec, "task-activating-gec": TaskActivatingGec, "selection": ZeroShotSelection}.items():
        for h in lists:
            assert build(kind, h, [-0.5 * i for i in range(len(h))]) == object.__new__(cls)._build_chat(h), kind
    print("The Slovene prompts are the same as in the study.\n")
    for m in sys.argv[1:]:
        print(f"--- {m}")
        for x in build(m, lists[1], [-0.32, -1.29, -4.1]):
            print(f"[{x['role']}] {x['content']}")
