"""The speech-augmented LLMs get the instruction that they were trained with.

The inference class of ../slollmasr holds the instruction of the later models. The two early models (2025) were trained with another one (exp_config.yaml
in ../exp/training/speechlm2/SlovenianGPT), and the class had it too until 22 February 2026."""
EARLY = "Transkribiraj naslednji posnetek:"
LATER = "Prepiši govor v slovensko besedilo:"


def set_instruction(cls, variant):
    """Put the right instruction into cls.run, where it is a constant."""
    if variant.startswith("conformer-ctc-"):
        code = cls.run.__code__
        assert LATER in code.co_consts
        cls.run.__code__ = code.replace(co_consts=tuple(EARLY if c == LATER else c for c in code.co_consts))
        assert EARLY in cls.run.__code__.co_consts and LATER not in cls.run.__code__.co_consts
        print(f"{variant}: instruction '{EARLY}'", flush=True)
