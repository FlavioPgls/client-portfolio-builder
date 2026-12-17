"""Simplified Italian taxation of an ETF portfolio (regime amministrato).

Rules implemented (a deliberate simplification, documented in the app):

* capital gains are taxed when realised (sales at rebalancing or at liquidation) at
  **26%**, or **12.5%** for the euro government bond ETF (white-list sovereign issuers);
* cost basis is the **average cost** of each position (costo medio ponderato);
* for ETFs, gains are *redditi di capitale*: they cannot be offset by losses. Losses on
  any instrument are *redditi diversi* and go to a loss carry-forward ("zainetto fiscale")
  usable for **4 years after the year of realisation**, only against *redditi diversi*:
  here, gains on the physical gold **ETC**;
* **imposta di bollo** of 0.20% a year on the portfolio value, charged pro-rata at each
  year end;
* distributions of distributing ETFs are treated as reinvested (adjusted prices) and
  therefore taxed only when the position is sold: in reality they are taxed when paid.
  The custom-portfolio builder (``builder.py``) taxes dividends and distributions when
  paid instead, through ``BacktestConfig.income_tax_drag``.

Custom instruments carry their own ``TaxRule`` (rate and whether gains can absorb losses):
gains on single stocks and ETCs are *redditi diversi*, gains on ETFs are not.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field

from cpb import config

CAPITAL_GAINS_RATE = 0.26
GOVT_BOND_RATE = 0.125
STAMP_DUTY_RATE = 0.002
LOSS_CARRY_YEARS = 4

# Asset classes whose gains are "redditi diversi" (can absorb losses from the carry-forward).
ETC_CLASSES: frozenset[str] = frozenset({config.GOLD})
REDUCED_RATE_CLASSES: frozenset[str] = frozenset({config.BOND_GOV})


@dataclass(frozen=True)
class TaxRule:
    """Tax treatment of the realised gains of one instrument.

    Attributes:
        rate: Tax rate on realised gains (decimal).
        offsets_losses: True if gains are *redditi diversi* and can absorb the loss
            carry-forward (single stocks, bonds, ETCs); False for ETFs.
    """

    rate: float
    offsets_losses: bool


def tax_rate(asset_class: str) -> float:
    """Tax rate on realised gains for an asset class."""
    return GOVT_BOND_RATE if asset_class in REDUCED_RATE_CLASSES else CAPITAL_GAINS_RATE


def default_rule(asset_class: str) -> TaxRule:
    """Tax rule of a model-portfolio asset class."""
    return TaxRule(rate=tax_rate(asset_class), offsets_losses=asset_class in ETC_CLASSES)


def blended_rate(weights: Mapping[str, float]) -> float:
    """Weighted average gain tax rate of a portfolio (used by the Monte Carlo estimate)."""
    total = sum(weights.values())
    if total <= 0:
        return CAPITAL_GAINS_RATE
    return sum(w * tax_rate(k) for k, w in weights.items()) / total


@dataclass
class LossCarryForward:
    """Realised losses available to offset future ETC gains (FIFO, 4-year expiry)."""

    entries: list[list[float]] = field(default_factory=list)  # [year_realised, amount]

    def add(self, year: int, amount: float) -> None:
        """Record a realised loss (positive amount)."""
        if amount > 0:
            self.entries.append([float(year), float(amount)])

    def expire(self, year: int) -> None:
        """Drop losses that can no longer be used in ``year``."""
        self.entries = [e for e in self.entries if year <= e[0] + LOSS_CARRY_YEARS and e[1] > 0]

    def use(self, year: int, amount: float) -> float:
        """Consume up to ``amount`` of valid losses (oldest first); return the amount used."""
        self.expire(year)
        used = 0.0
        for entry in self.entries:
            if used >= amount:
                break
            take = min(entry[1], amount - used)
            entry[1] -= take
            used += take
        self.entries = [e for e in self.entries if e[1] > 1e-12]
        return used

    @property
    def total(self) -> float:
        """Total amount of losses still recorded (not yet expired as of the last use)."""
        return float(sum(e[1] for e in self.entries))


@dataclass
class TaxLedger:
    """Tax state of a portfolio: the loss carry-forward.

    ``rules`` maps instrument keys to their ``TaxRule``; keys without a rule are treated
    as asset classes of the model portfolios (see ``default_rule``).
    """

    losses: LossCarryForward = field(default_factory=LossCarryForward)
    paid: float = 0.0
    rules: Mapping[str, TaxRule] = field(default_factory=dict)

    def rule(self, asset: str) -> TaxRule:
        """Tax rule of an instrument (explicit rule, else the asset-class default)."""
        return self.rules.get(asset) or default_rule(asset)

    def tax_due(self, gains: Mapping[str, float], year: int, commit: bool = True) -> float:
        """Tax on a set of realised gains (negative = losses) in ``year``.

        With ``commit=False`` the ledger is left untouched (used to iterate on trades).
        """
        ledger = self if commit else copy.deepcopy(self)
        tax = 0.0
        for gain in gains.values():
            if gain < 0:
                ledger.losses.add(year, -gain)
        for asset, gain in gains.items():
            if gain <= 0:
                continue
            rule = ledger.rule(asset)
            taxable = gain
            if rule.offsets_losses:
                taxable -= ledger.losses.use(year, gain)
            tax += rule.rate * taxable
        if commit:
            self.paid += tax
        return tax
