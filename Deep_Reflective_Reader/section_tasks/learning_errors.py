"""Generation failure contracts independent of providers and model imports."""


class LearningTranslationError(ValueError):
    def __init__(self, code: str, *, outcome_known: bool = True):
        self.code = code
        self.outcome_known = outcome_known
        super().__init__(code)


class LearningHintsError(ValueError):
    def __init__(self, code, *, outcome_known=True):
        self.code, self.outcome_known = code, outcome_known
        super().__init__(code)
