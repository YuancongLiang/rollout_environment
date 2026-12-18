class EnvironmentError(RuntimeError):
    """A runtime failure, never a task's ordinary business error."""
    def __init__(self, code, detail="", *, uncertain=False):
        self.code, self.detail, self.uncertain = code, str(detail), uncertain
        super().__init__(f"{code}: {detail}")

    def as_dict(self):
        return dict(code=self.code, detail=self.detail, uncertain=self.uncertain)
