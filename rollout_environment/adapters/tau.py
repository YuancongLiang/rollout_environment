"""The same session protocol for all four v2 domains."""
from .banking import BankingAdapter
from ..tau_contract import validate_environment


class TauAdapter(BankingAdapter):
    name = 'tau_bench'

    def __init__(self, environment):
        self.task = validate_environment(environment)
        self.terminated = self.truncated = False
        self.events = []
        self.trajectory = None
        self.requests = {}
