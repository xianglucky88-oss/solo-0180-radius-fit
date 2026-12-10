"""Invocation accounting shared by residual and derivative callbacks."""
from dataclasses import dataclass


class BudgetExhausted(Exception):
    pass


@dataclass
class Budget:
    limit: int
    used: int = 0

    def call(self, callback, point):
        if self.used >= self.limit:
            raise BudgetExhausted
        self.used += 1
        return callback(point)
