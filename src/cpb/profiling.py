"""Client questionnaire, scoring and mapping to one of five risk profiles.

The questionnaire is *inspired by* MiFID suitability logic; it is not a regulatory test.

Scoring model
-------------
Every answer carries 0-100 points (documented below). Questions feed one of two
sub-scores, each a weighted average on a 0-100 scale:

* **tolerance** (willingness to take risk): objective, reaction to losses, experience;
* **capacity** (ability to bear losses): age, horizon, share of wealth, income stability,
  short-term liquidity needs.

The overall score is ``min(tolerance, capacity)``: since the score -> profile mapping is
monotone, the resulting profile is the more prudent of the two ("il più prudente tra
tolleranza e capacità").

Prudential caps are then applied (the strictest wins):

* horizon < 3 years -> at most *Moderato*;
* horizon 3-5 years -> at most *Bilanciato*;
* high liquidity need (> 50% within 2 years) -> at most *Moderato*;
* medium liquidity need (20-50%) -> at most *Bilanciato*;
* low loss capacity: investment > 75% of wealth *or* uncertain income -> at most
  *Bilanciato*; both together -> at most *Moderato*;
* no experience with financial instruments -> at most *Bilanciato*.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from cpb.config import PROFILES

TOLERANCE = "tolleranza"
CAPACITY = "capacità"


@dataclass(frozen=True)
class Option:
    """A closed answer with its documented score (0-100)."""

    label: str
    points: int


@dataclass(frozen=True)
class Question:
    """A questionnaire item.

    Attributes:
        key: Identifier used in answer dictionaries.
        text: Question shown to the client.
        options: Possible answers, ordered from most prudent to least prudent.
        dimension: Sub-score the question feeds (tolerance or capacity).
        weight: Weight inside its sub-score (weights of a dimension sum to 1).
        help: Short explanation of why the question is asked.
    """

    key: str
    text: str
    options: tuple[Option, ...]
    dimension: str
    weight: float
    help: str = ""

    def option(self, index: int) -> Option:
        """Return the option at ``index`` (raises ValueError if out of range)."""
        if not 0 <= index < len(self.options):
            raise ValueError(f"Risposta non valida per '{self.key}': {index}")
        return self.options[index]


QUESTIONS: tuple[Question, ...] = (
    Question(
        key="age",
        text="Qual è la tua età?",
        options=(
            Option("Oltre 70 anni", 10),
            Option("61-70 anni", 30),
            Option("46-60 anni", 55),
            Option("30-45 anni", 80),
            Option("Meno di 30 anni", 100),
        ),
        dimension=CAPACITY,
        weight=0.15,
        help="Con l'età si riduce, in genere, il tempo per recuperare eventuali perdite.",
    ),
    Question(
        key="horizon",
        text="Per quanto tempo prevedi di mantenere l'investimento?",
        options=(
            Option("Meno di 3 anni", 0),
            Option("3-5 anni", 35),
            Option("5-10 anni", 70),
            Option("Oltre 10 anni", 100),
        ),
        dimension=CAPACITY,
        weight=0.30,
        help="Un orizzonte lungo consente di attraversare le fasi negative dei mercati.",
    ),
    Question(
        key="objective",
        text="Qual è l'obiettivo principale dell'investimento?",
        options=(
            Option("Preservare il capitale", 0),
            Option("Ottenere un reddito regolare", 35),
            Option("Crescita moderata del capitale", 70),
            Option("Crescita elevata del capitale", 100),
        ),
        dimension=TOLERANCE,
        weight=0.35,
        help="Obiettivi di crescita più ambiziosi richiedono di accettare più rischio.",
    ),
    Question(
        key="loss_reaction",
        text="Il tuo portafoglio perde il 20% in 6 mesi: cosa fai?",
        options=(
            Option("Vendo tutto", 0),
            Option("Vendo una parte", 30),
            Option("Mantengo l'investimento", 70),
            Option("Investo altro capitale", 100),
        ),
        dimension=TOLERANCE,
        weight=0.40,
        help="La reazione emotiva alle perdite è il miglior indicatore della tolleranza.",
    ),
    Question(
        key="experience",
        text="Qual è la tua esperienza e conoscenza degli strumenti finanziari?",
        options=(
            Option("Nessuna", 0),
            Option("Base (conti deposito, titoli di Stato)", 35),
            Option("Buona (fondi, ETF, obbligazioni)", 70),
            Option("Avanzata (azioni, derivati, gestione attiva)", 100),
        ),
        dimension=TOLERANCE,
        weight=0.25,
        help="Strumenti più complessi richiedono maggiore consapevolezza dei rischi.",
    ),
    Question(
        key="wealth_share",
        text="Quale quota del tuo patrimonio complessivo rappresenta questo investimento?",
        options=(
            Option("Oltre il 75%", 0),
            Option("50-75%", 35),
            Option("25-50%", 70),
            Option("Meno del 25%", 100),
        ),
        dimension=CAPACITY,
        weight=0.20,
        help="Più l'investimento pesa sul patrimonio, minore è la capacità di sostenere perdite.",
    ),
    Question(
        key="income",
        text="Come descriveresti la stabilità del tuo reddito?",
        options=(
            Option("Incerto o assente", 0),
            Option("Variabile", 40),
            Option("Stabile", 75),
            Option("Molto stabile, con buona capacità di risparmio", 100),
        ),
        dimension=CAPACITY,
        weight=0.20,
        help="Un reddito stabile riduce la probabilità di dover disinvestire nei momenti peggiori.",
    ),
    Question(
        key="liquidity",
        text="Prevedi di dover disinvestire una parte significativa nei prossimi 2 anni?",
        options=(
            Option("Sì, oltre il 50%", 0),
            Option("Sì, tra il 20% e il 50%", 35),
            Option("Poco probabile (meno del 20%)", 70),
            Option("No", 100),
        ),
        dimension=CAPACITY,
        weight=0.15,
        help="Esigenze di liquidità vicine impongono di limitare le oscillazioni del portafoglio.",
    ),
)

QUESTIONS_BY_KEY: dict[str, Question] = {q.key: q for q in QUESTIONS}

# Score thresholds: [0,20) Prudente, [20,40) Moderato, [40,60) Bilanciato,
# [60,80) Dinamico, [80,100] Aggressivo.
SCORE_THRESHOLDS: tuple[float, ...] = (20.0, 40.0, 60.0, 80.0)


@dataclass(frozen=True)
class Contribution:
    """How one answer contributed to its sub-score."""

    key: str
    question: str
    answer: str
    dimension: str
    points: int
    weight: float

    @property
    def weighted_points(self) -> float:
        """Points times weight (contribution to the 0-100 sub-score)."""
        return self.points * self.weight

    @property
    def direction(self) -> str:
        """Plain-language effect of the answer on the risk level."""
        if self.points >= 67:
            return "aumenta il profilo"
        if self.points <= 33:
            return "riduce il profilo"
        return "neutra"


@dataclass(frozen=True)
class Cap:
    """A prudential constraint that limits the maximum profile."""

    rule: str
    max_profile: str


@dataclass
class ProfileResult:
    """Outcome of the questionnaire."""

    tolerance_score: float
    capacity_score: float
    score: float
    profile_from_tolerance: str
    profile_from_capacity: str
    profile_from_score: str
    caps: list[Cap] = field(default_factory=list)
    final_profile: str = ""
    contributions: list[Contribution] = field(default_factory=list)

    @property
    def binding_dimension(self) -> str:
        """Which sub-score determined the score (the lower one)."""
        return TOLERANCE if self.tolerance_score <= self.capacity_score else CAPACITY

    @property
    def is_capped(self) -> bool:
        """True if a prudential cap lowered the profile."""
        return profile_index(self.final_profile) < profile_index(self.profile_from_score)


def profile_index(profile: str) -> int:
    """Position of a profile in the risk ladder (0 = Prudente)."""
    try:
        return PROFILES.index(profile)
    except ValueError as exc:
        raise ValueError(f"Profilo sconosciuto: {profile}") from exc


def more_prudent(a: str, b: str) -> str:
    """Return the more prudent of two profiles."""
    return a if profile_index(a) <= profile_index(b) else b


def score_to_profile(score: float) -> str:
    """Map a 0-100 score to a profile name."""
    if not 0.0 <= score <= 100.0:
        raise ValueError(f"Punteggio fuori scala: {score}")
    for threshold, profile in zip(SCORE_THRESHOLDS, PROFILES, strict=False):
        if score < threshold:
            return profile
    return PROFILES[-1]


def _validate_answers(answers: Mapping[str, int]) -> None:
    missing = [q.key for q in QUESTIONS if q.key not in answers]
    if missing:
        raise ValueError(f"Risposte mancanti: {', '.join(missing)}")
    for q in QUESTIONS:
        q.option(int(answers[q.key]))


def _sub_score(contributions: list[Contribution], dimension: str) -> float:
    items = [c for c in contributions if c.dimension == dimension]
    total_weight = sum(c.weight for c in items)
    return sum(c.weighted_points for c in items) / total_weight


def prudential_caps(answers: Mapping[str, int]) -> list[Cap]:
    """Return the prudential caps triggered by the answers (see module docstring)."""
    caps: list[Cap] = []
    horizon = QUESTIONS_BY_KEY["horizon"].option(answers["horizon"]).label
    liquidity = int(answers["liquidity"])
    wealth_share = int(answers["wealth_share"])
    income = int(answers["income"])
    experience = int(answers["experience"])

    if answers["horizon"] == 0:
        caps.append(Cap(f"Orizzonte temporale breve ({horizon.lower()})", "Moderato"))
    elif answers["horizon"] == 1:
        caps.append(Cap(f"Orizzonte temporale di {horizon}", "Bilanciato"))

    if liquidity == 0:
        caps.append(Cap("Esigenza di liquidità elevata nei prossimi 2 anni", "Moderato"))
    elif liquidity == 1:
        caps.append(Cap("Esigenza di liquidità media nei prossimi 2 anni", "Bilanciato"))

    concentrated = wealth_share == 0
    uncertain_income = income == 0
    if concentrated and uncertain_income:
        caps.append(
            Cap(
                "Bassa capacità di sostenere perdite (patrimonio concentrato e reddito incerto)",
                "Moderato",
            )
        )
    elif concentrated:
        caps.append(Cap("Investimento superiore al 75% del patrimonio", "Bilanciato"))
    elif uncertain_income:
        caps.append(Cap("Reddito incerto o assente", "Bilanciato"))

    if experience == 0:
        caps.append(Cap("Nessuna esperienza con gli strumenti finanziari", "Bilanciato"))
    return caps


def evaluate(answers: Mapping[str, int]) -> ProfileResult:
    """Score the questionnaire and determine the final profile.

    Args:
        answers: Mapping question key -> index of the chosen option.

    Returns:
        A ``ProfileResult`` with sub-scores, the triggered caps and the final profile.
    """
    _validate_answers(answers)
    contributions = []
    for q in QUESTIONS:
        opt = q.option(int(answers[q.key]))
        contributions.append(
            Contribution(q.key, q.text, opt.label, q.dimension, opt.points, q.weight)
        )
    tolerance = _sub_score(contributions, TOLERANCE)
    capacity = _sub_score(contributions, CAPACITY)
    score = min(tolerance, capacity)
    from_score = score_to_profile(score)
    caps = prudential_caps(answers)
    final = from_score
    for cap in caps:
        final = more_prudent(final, cap.max_profile)
    return ProfileResult(
        tolerance_score=tolerance,
        capacity_score=capacity,
        score=score,
        profile_from_tolerance=score_to_profile(tolerance),
        profile_from_capacity=score_to_profile(capacity),
        profile_from_score=from_score,
        caps=caps,
        final_profile=final,
        contributions=contributions,
    )


def explain(result: ProfileResult) -> list[str]:
    """Plain-language explanation of the result, for the client."""
    lines = [
        f"Tolleranza al rischio: {result.tolerance_score:.0f}/100 "
        f"(→ {result.profile_from_tolerance}).",
        f"Capacità di sostenere perdite: {result.capacity_score:.0f}/100 "
        f"(→ {result.profile_from_capacity}).",
    ]
    if result.binding_dimension == TOLERANCE:
        lines.append(
            "Il punteggio complessivo coincide con la tolleranza, che è la componente più prudente."
        )
    else:
        lines.append(
            "Il punteggio complessivo coincide con la capacità di sostenere perdite, che è la "
            "componente più prudente."
        )
    if result.is_capped:
        rules = "; ".join(c.rule.lower() for c in result.caps)
        lines.append(
            f"Vincoli prudenziali applicati ({rules}): il profilo passa da "
            f"{result.profile_from_score} a {result.final_profile}."
        )
    elif result.caps:
        lines.append(
            "Sono presenti vincoli prudenziali, ma non modificano il profilo risultante dal "
            "punteggio."
        )
    up = [c for c in result.contributions if c.direction == "aumenta il profilo"]
    down = [c for c in result.contributions if c.direction == "riduce il profilo"]
    if up:
        lines.append("Risposte che spingono verso più rischio: " + ", ".join(_short(c) for c in up))
    if down:
        lines.append(
            "Risposte che spingono verso meno rischio: " + ", ".join(_short(c) for c in down)
        )
    return lines


_SHORT_NAMES = {
    "age": "età",
    "horizon": "orizzonte",
    "objective": "obiettivo",
    "loss_reaction": "reazione alle perdite",
    "experience": "esperienza",
    "wealth_share": "quota del patrimonio",
    "income": "stabilità del reddito",
    "liquidity": "esigenze di liquidità",
}


def _short(c: Contribution) -> str:
    return f"{_SHORT_NAMES.get(c.key, c.key)} ({c.answer.lower()})"


def override_warning(computed: str, chosen: str) -> str | None:
    """Warning to show when the user overrides the computed profile; None if equal."""
    diff = profile_index(chosen) - profile_index(computed)
    if diff > 0:
        return (
            f"Hai scelto un profilo più rischioso ({chosen}) di quello risultante dal "
            f"questionario ({computed}). In un contesto reale questa scelta richiederebbe una "
            "motivazione documentata e una verifica di adeguatezza da parte del consulente."
        )
    if diff < 0:
        return (
            f"Hai scelto un profilo più prudente ({chosen}) di quello risultante dal "
            f"questionario ({computed}). È una scelta conservativa: i rendimenti attesi "
            "saranno, in media, più contenuti."
        )
    return None
