"""Investment universe, model-portfolio weights, risk profiles and global parameters.

Everything a user may reasonably want to tweak (tickers, TER assumptions, model weights,
profile ranges, default parameters) lives here, in one place.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR: Final[Path] = Path(__file__).resolve().parents[2]
DATA_DIR: Final[Path] = ROOT_DIR / "data"
CACHE_DIR: Final[Path] = DATA_DIR / "cache"
SAMPLE_DIR: Final[Path] = DATA_DIR / "sample"
PRICES_FILE: Final[str] = "prices.parquet"
METADATA_FILE: Final[str] = "metadata.json"

# ---------------------------------------------------------------------------
# Asset classes
# ---------------------------------------------------------------------------
EQ_GLOBAL: Final[str] = "eq_global"
EQ_EM: Final[str] = "eq_em"
BOND_GOV: Final[str] = "bond_gov"
BOND_CORP: Final[str] = "bond_corp"
GOLD: Final[str] = "gold"
CASH: Final[str] = "cash"

ASSET_CLASSES: Final[tuple[str, ...]] = (EQ_GLOBAL, EQ_EM, BOND_GOV, BOND_CORP, GOLD, CASH)

ASSET_CLASS_LABELS: Final[dict[str, str]] = {
    EQ_GLOBAL: "Azionario Globale Sviluppati",
    EQ_EM: "Azionario Mercati Emergenti",
    BOND_GOV: "Obbligazionario Governativo Euro",
    BOND_CORP: "Obbligazionario Corporate Euro",
    GOLD: "Oro fisico",
    CASH: "Monetario Euro",
}

ASSET_CLASS_SHORT: Final[dict[str, str]] = {
    EQ_GLOBAL: "Az. Globale",
    EQ_EM: "Az. Emergenti",
    BOND_GOV: "Gov. Euro",
    BOND_CORP: "Corp. Euro",
    GOLD: "Oro",
    CASH: "Monetario",
}

# Macro bucket of each class, used for the equity / bond / alternative / cash split.
ASSET_CLASS_BUCKET: Final[dict[str, str]] = {
    EQ_GLOBAL: "Azionario",
    EQ_EM: "Azionario",
    BOND_GOV: "Obbligazionario",
    BOND_CORP: "Obbligazionario",
    GOLD: "Alternativi",
    CASH: "Monetario",
}
BUCKETS: Final[tuple[str, ...]] = ("Azionario", "Obbligazionario", "Alternativi", "Monetario")


# ---------------------------------------------------------------------------
# Instruments
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Instrument:
    """A listed instrument representing one asset class.

    Attributes:
        ticker: Yahoo Finance symbol (Borsa Italiana listing, ``.MI`` suffix, EUR prices).
        name: Fund name as reported by the issuer / Yahoo Finance.
        isin: ISIN code (empty string if not verified).
        asset_class: Key of the asset class the instrument represents.
        ter: Total expense ratio as a decimal (0.002 = 0.20%). Indicative assumption.
        distribution: "Accumulazione", "Distribuzione" or a short note for ETCs.
        ter_note: Provenance / caveat for the TER figure.
        isin_note: Provenance / caveat for the ISIN.
    """

    ticker: str
    name: str
    isin: str
    asset_class: str
    ter: float
    distribution: str
    ter_note: str = "indicativo, da verificare sul KID dell'emittente"
    isin_note: str = (
        "verificato su fonti pubbliche il 29/11/2026; ricontrollare sul KID dell'emittente"
    )


INSTRUMENTS: Final[dict[str, Instrument]] = {
    EQ_GLOBAL: Instrument(
        ticker="SWDA.MI",
        name="iShares Core MSCI World UCITS ETF USD (Acc)",
        isin="IE00B4L5Y983",
        asset_class=EQ_GLOBAL,
        ter=0.0020,  # indicativo, da verificare sul KID dell'emittente
        distribution="Accumulazione",
    ),
    EQ_EM: Instrument(
        ticker="EIMI.MI",
        name="iShares Core MSCI EM IMI UCITS ETF USD (Acc)",
        isin="IE00BKM4GZ66",
        asset_class=EQ_EM,
        ter=0.0018,  # indicativo, da verificare sul KID dell'emittente (non confermato)
        distribution="Accumulazione",
        ter_note="indicativo e non confermato da fonte pubblica: da verificare sul KID",
    ),
    BOND_GOV: Instrument(
        ticker="SEGA.MI",
        name="iShares Core € Govt Bond UCITS ETF EUR (Dist)",
        isin="IE00B4WXJJ64",
        asset_class=BOND_GOV,
        ter=0.0007,  # indicativo, da verificare sul KID dell'emittente
        distribution="Distribuzione",
    ),
    BOND_CORP: Instrument(
        ticker="IEAC.MI",
        name="iShares Core € Corp Bond UCITS ETF EUR (Dist)",
        isin="IE00B3F81R35",
        asset_class=BOND_CORP,
        ter=0.0009,  # indicativo, da verificare sul KID dell'emittente
        distribution="Distribuzione",
    ),
    GOLD: Instrument(
        ticker="SGLD.MI",
        name="Invesco Physical Gold ETC",
        isin="IE00B579F325",
        asset_class=GOLD,
        ter=0.0012,  # indicativo, da verificare sul KID dell'emittente
        distribution="Nessun provento (ETC)",
    ),
    CASH: Instrument(
        ticker="XEON.MI",
        name="Xtrackers II EUR Overnight Rate Swap UCITS ETF 1C",
        isin="LU0290358497",
        asset_class=CASH,
        ter=0.0010,  # indicativo, da verificare sul KID dell'emittente
        distribution="Accumulazione",
    ),
}

TICKER_TO_CLASS: Final[dict[str, str]] = {i.ticker: k for k, i in INSTRUMENTS.items()}

# Approximate modified duration (years) used only by the stress test. Assumption, not data.
STRESS_DURATION_YEARS: Final[dict[str, float]] = {
    BOND_GOV: 7.0,
    BOND_CORP: 4.5,
    CASH: 0.0,
}

# ---------------------------------------------------------------------------
# Risk profiles
# ---------------------------------------------------------------------------
PROFILES: Final[tuple[str, ...]] = ("Prudente", "Moderato", "Bilanciato", "Dinamico", "Aggressivo")


@dataclass(frozen=True)
class ProfileSpec:
    """Descriptive characteristics of a risk profile.

    Attributes:
        name: Profile name.
        vol_min: Lower bound of the indicative annual volatility target (decimal).
        vol_max: Upper bound of the indicative annual volatility target (decimal).
        max_equity: Indicative maximum equity share (decimal).
        description: Plain-language description for the client.
        logic: Rationale of the model portfolio.
    """

    name: str
    vol_min: float
    vol_max: float
    max_equity: float
    description: str
    logic: str


PROFILE_SPECS: Final[dict[str, ProfileSpec]] = {
    "Prudente": ProfileSpec(
        name="Prudente",
        vol_min=0.02,
        vol_max=0.05,
        max_equity=0.15,
        description=(
            "Priorità alla conservazione del capitale. Si accettano rendimenti contenuti in "
            "cambio di oscillazioni ridotte; le perdite temporanee dovrebbero restare limitate."
        ),
        logic=(
            "Prevalenza di obbligazioni euro di alta qualità e liquidità, con una piccola quota "
            "azionaria e di oro per diversificare."
        ),
    ),
    "Moderato": ProfileSpec(
        name="Moderato",
        vol_min=0.04,
        vol_max=0.07,
        max_equity=0.30,
        description=(
            "Si cerca una crescita graduale del capitale accettando oscillazioni moderate. "
            "Adatto a orizzonti medi e a chi tollera perdite temporanee contenute."
        ),
        logic=(
            "Base obbligazionaria ampia, quota azionaria globale limitata e oro come elemento "
            "di diversificazione rispetto ad azioni e tassi."
        ),
    ),
    "Bilanciato": ProfileSpec(
        name="Bilanciato",
        vol_min=0.06,
        vol_max=0.10,
        max_equity=0.50,
        description=(
            "Equilibrio tra crescita e stabilità. Si accettano oscillazioni intermedie e "
            "periodi di perdita, con un orizzonte di almeno 5 anni."
        ),
        logic=(
            "Azioni e obbligazioni con pesi simili: le obbligazioni attenuano le fasi negative "
            "dei mercati azionari, che guidano la crescita di lungo periodo."
        ),
    ),
    "Dinamico": ProfileSpec(
        name="Dinamico",
        vol_min=0.08,
        vol_max=0.13,
        max_equity=0.70,
        description=(
            "Obiettivo di crescita del capitale nel lungo periodo. Si accettano oscillazioni "
            "significative e perdite temporanee anche ampie."
        ),
        logic=(
            "Prevalenza azionaria globale con una componente obbligazionaria e di oro che "
            "riduce, senza eliminarla, la volatilità complessiva."
        ),
    ),
    "Aggressivo": ProfileSpec(
        name="Aggressivo",
        vol_min=0.10,
        vol_max=0.16,
        max_equity=0.90,
        description=(
            "Massima crescita attesa nel lungo periodo. Si accettano forti oscillazioni e "
            "perdite temporanee rilevanti, con un orizzonte lungo (oltre 10 anni)."
        ),
        logic=(
            "Portafoglio quasi interamente azionario, diversificato tra paesi sviluppati ed "
            "emergenti, con una quota di oro come parziale copertura."
        ),
    ),
}

# Model portfolio weights in percent. Each profile must sum to exactly 100 (tested).
MODEL_WEIGHTS_PCT: Final[dict[str, dict[str, int]]] = {
    "Prudente": {EQ_GLOBAL: 8, EQ_EM: 2, BOND_GOV: 40, BOND_CORP: 25, GOLD: 5, CASH: 20},
    "Moderato": {EQ_GLOBAL: 20, EQ_EM: 5, BOND_GOV: 35, BOND_CORP: 20, GOLD: 10, CASH: 10},
    "Bilanciato": {EQ_GLOBAL: 38, EQ_EM: 7, BOND_GOV: 25, BOND_CORP: 15, GOLD: 10, CASH: 5},
    "Dinamico": {EQ_GLOBAL: 55, EQ_EM: 10, BOND_GOV: 15, BOND_CORP: 10, GOLD: 10, CASH: 0},
    "Aggressivo": {EQ_GLOBAL: 72, EQ_EM: 13, BOND_GOV: 5, BOND_CORP: 0, GOLD: 10, CASH: 0},
}

# ---------------------------------------------------------------------------
# Benchmarks (weights as decimals)
# ---------------------------------------------------------------------------
BENCHMARKS: Final[dict[str, dict[str, float]]] = {
    "100% Azionario Globale": {EQ_GLOBAL: 1.0},
    "60/40 Az. Globale / Gov. Euro": {EQ_GLOBAL: 0.6, BOND_GOV: 0.4},
    "Equal-weight (6 classi)": {k: 1.0 / len(ASSET_CLASSES) for k in ASSET_CLASSES},
}

# ---------------------------------------------------------------------------
# Global parameters
# ---------------------------------------------------------------------------
TRADING_DAYS_PER_YEAR: Final[int] = 252
MONTHS_PER_YEAR: Final[int] = 12
DAYS_PER_YEAR: Final[float] = 365.25

JUMP_THRESHOLD: Final[float] = 0.25  # flag daily moves larger than 25%
MAX_FFILL_DAYS: Final[int] = 5  # max consecutive missing days filled forward
DOWNLOAD_TIMEOUT_S: Final[int] = 30

REBALANCING_OPTIONS: Final[dict[str, str]] = {
    "none": "Nessuno (buy & hold)",
    "annual": "Annuale",
    "semiannual": "Semestrale",
    "quarterly": "Trimestrale",
    "bands": "A bande di tolleranza",
}

DEFAULT_INITIAL_CAPITAL: Final[float] = 100_000.0
DEFAULT_TC_BPS: Final[float] = 10.0  # transaction costs, basis points of traded value
DEFAULT_REBALANCING: Final[str] = "annual"

MC_DEFAULT_PATHS: Final[int] = 10_000
MC_SEED: Final[int] = 42
MC_DEFAULT_BLOCK_MONTHS: Final[int] = 12
MC_DEFAULT_HAIRCUT: Final[float] = 0.01  # -1 pp per year on the historical mean
MC_DEFAULT_INFLATION: Final[float] = 0.02
MC_PERCENTILES: Final[tuple[int, ...]] = (5, 25, 50, 75, 95)

MC_SCENARIOS: Final[dict[str, dict[str, float]]] = {
    "Prudente": {"haircut": 0.025, "vol_multiplier": 1.2},
    "Base": {"haircut": MC_DEFAULT_HAIRCUT, "vol_multiplier": 1.0},
    "Favorevole": {"haircut": 0.0, "vol_multiplier": 1.0},
}

DATA_SOURCE_NOTE: Final[str] = "Fonte: elaborazioni su prezzi rettificati Yahoo Finance"
SYNTHETIC_SOURCE_NOTE: Final[str] = "Fonte: DATI SINTETICI generati per test (non reali)"

DISCLAIMER: Final[str] = (
    "Client Portfolio Builder è uno strumento dimostrativo a scopo didattico. Non costituisce "
    "consulenza in materia di investimenti, né raccomandazione personalizzata, né offerta di "
    "strumenti finanziari. Il questionario non è un test di adeguatezza MiFID. I rendimenti "
    "passati non sono indicativi di quelli futuri; le simulazioni sono basate su ipotesi e "
    "possono differire significativamente dai risultati reali. I dati provengono da fonti "
    "pubbliche e possono contenere errori."
)

BACKTEST_WARNING: Final[str] = (
    "I rendimenti passati non sono indicativi di quelli futuri. "
    "Backtest su periodo limitato e senza imposte."
)

AUTHOR: Final[str] = "Flavio Francesco Pugliese"
AUTHOR_LINKEDIN: Final[str] = "https://www.linkedin.com/in/flaviopugliese"
APP_NAME: Final[str] = "Client Portfolio Builder"
