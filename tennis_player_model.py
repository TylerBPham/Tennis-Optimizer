"""Personal Tennis Optimizer: Phase 1, v0.1.

A static, independent Beta-Bernoulli model of seven player's *reported*
skill-assessment probabilities, not calibrated technical abilities.

Protocol: for each skill, ask whether the player met the agreed performance
target on most relevant opportunities in an eligible match. The target and
comparison context must remain consistent for the observations being pooled.
Do not score free-form silence as a negative, or turn multiple descriptions
of the same session into multiple trials.

Run: python tennis_player_model.py
No third-party dependencies (Python 3.10+).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from math import sqrt, isfinite
import json
from pathlib import Path

MODEL_VERSION = "0.1"
PROTOCOL = "session_self_report_v1"


class Skill(str, Enum):
    FOREHAND = "forehand"
    BACKHAND = "backhand"
    FIRST_SERVE = "first_serve"
    SECOND_SERVE = "second_serve"
    RETURN = "return"
    VOLLEY = "volley"
    OVERHEAD = "overhead"


class Response(str, Enum):
    MET_TARGET = "met_target"
    MISSED_TARGET = "missed_target"
    NO_OPPORTUNITY = "no_opportunity"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Observation:
    observation_id: str
    session_id: str
    skill: Skill
    response: Response
    raw_text: str = ""
    context: str = ""
    protocol: str = PROTOCOL

    def __post_init__(self):
        if not all(isinstance(v, str) and v.strip()
                   for v in (self.observation_id, self.session_id)):
            raise ValueError("Nonempty observation and session IDs required.")
        if not isinstance(self.skill, Skill) or not isinstance(self.response, Response):
            raise TypeError("Use Skill and Response enums.")
        if not isinstance(self.raw_text, str) or not isinstance(self.context, str):
            raise TypeError("Raw text and context must be strings.")
        if self.protocol != PROTOCOL:
            raise ValueError("Evaluation requires a consistent known protocol.")

    @property
    def outcome(self) -> int | None:
        """Only an explicit eligible-session assessment provides a trial."""
        if self.response == Response.MET_TARGET:
            return 1
        if self.response == Response.MISSED_TARGET:
            return 0
        return None


@dataclass(frozen=True)
class BetaBelief:
    alpha: float = 1.0
    beta: float = 1.0

    def __post_init__(self):
        if not all(isfinite(v) and v > 0 for v in (self.alpha, self.beta)):
            raise ValueError("Beta parameters must be positive and finite.")

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        a, b = self.alpha, self.beta
        return a * b / ((a + b) ** 2 * (a + b + 1))

    @property
    def std(self) -> float:
        return sqrt(self.variance)

    def updated(self, outcome: int) -> BetaBelief:
        if outcome not in (0, 1):
            raise ValueError("Expected a binary outcome.")
        return BetaBelief(self.alpha + outcome, self.beta + 1 - outcome)


class PlayerModel:
    """Stores raw evidence and updates a separate posterior per skill.

    One scored observation per skill per session. Unscored observations can
    be retained alongside a later explicit assessment. Context is recorded
    but not used for adjustment in v0; do not pool noncomparable sessions.
    """

    def __init__(self, player_id: str, prior: BetaBelief | None = None):
        if not isinstance(player_id, str) or not player_id.strip():
            raise ValueError("A nonempty player ID is required.")
        self.player_id = player_id
        self.prior = prior if prior is not None else BetaBelief()
        self._beliefs = {skill: self.prior for skill in Skill}
        self._observations: dict[str, Observation] = {}
        self._scored: dict[tuple[str, Skill], str] = {}
        self._counts = {skill: [0, 0] for skill in Skill}  # success, failure

    @property
    def observations(self) -> tuple[Observation, ...]:
        return tuple(self._observations.values())

    def belief(self, skill: Skill) -> BetaBelief:
        return self._beliefs[skill]

    def observe(self, observation: Observation) -> bool:
        """Return True for an accepted new observation; False for exact replay.

        Raise on ID collisions or a second scored assessment for a skill in
        the same session. The caller must resolve contradictory reports before
        adding them, rather than silently replacing or double-counting data.
        """
        existing = self._observations.get(observation.observation_id)
        if existing is not None:
            if existing == observation:
                return False
            raise ValueError("Observation ID collision.")
        key = (observation.session_id, observation.skill)
        outcome = observation.outcome
        if outcome is not None:
            if key in self._scored:
                raise ValueError("Skill already assessed in this session.")
            self._beliefs[observation.skill] = self.belief(observation.skill).updated(outcome)
            self._counts[observation.skill][0 if outcome == 1 else 1] += 1
            self._scored[key] = observation.observation_id
        self._observations[observation.observation_id] = observation
        return True

    def state_vector(self) -> tuple[float, ...]:
        """Posterior means in the fixed order defined by Skill."""
        return tuple(self.belief(skill).mean for skill in Skill)

    def summary(self) -> dict[str, dict]:
        results = {}
        for skill in Skill:
            a = self.belief(skill)
            yes, no = self._counts[skill]
            n = yes + no
            results[skill.value] = {
                "posterior_mean": a.mean,
                "posterior_std": a.std,
                "alpha": a.alpha,
                "beta": a.beta,
                "assessed_sessions": n,
                "empirical_rate": yes / n if n else None,
                "prior_only": n == 0,
            }
        return results

    def save(self, path: str | Path) -> None:
        """Persist evidence, prior, and version; posterior is reproducible."""
        payload = {
            "model_version": MODEL_VERSION,
            "player_id": self.player_id,
            "protocol": PROTOCOL,
            "prior": asdict(self.prior),
            "observations": [asdict(o) for o in self.observations],
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> PlayerModel:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload["model_version"] != MODEL_VERSION or payload["protocol"] != PROTOCOL:
            raise ValueError("Unsupported model or protocol version.")
        model = cls(payload["player_id"], BetaBelief(**payload["prior"]))
        for record in payload["observations"]:
            record["skill"] = Skill(record["skill"])
            record["response"] = Response(record["response"])
            model.observe(Observation(**record))
        return model


def demo() -> None:
    """Synthetic example only, not empirical player evidence."""
    player = PlayerModel("synthetic-demo")
    rows = [
        ("m1", Skill.FOREHAND, Response.MET_TARGET),
        ("m1", Skill.VOLLEY, Response.MISSED_TARGET),
        ("m2", Skill.FOREHAND, Response.MET_TARGET),
        ("m2", Skill.VOLLEY, Response.NO_OPPORTUNITY),
        ("m3", Skill.FOREHAND, Response.MET_TARGET),
        ("m3", Skill.VOLLEY, Response.MISSED_TARGET),
        ("m4", Skill.FOREHAND, Response.MISSED_TARGET),
        ("m4", Skill.VOLLEY, Response.MET_TARGET),
    ]
    print("Synthetic sequential evidence:")
    for i, (session, skill, response) in enumerate(rows):
        player.observe(Observation(f"o{i}", session, skill, response))
        belief = player.belief(skill)
        print(f"{session} {skill.value:12} {response.value:16} "
              f"Beta({belief.alpha:g}, {belief.beta:g}) mean={belief.mean:.3f}")
    print("\nSkill summary (uncertainty is posterior SD, not a confidence score):")
    print(f"{'Skill':<15} {'Mean':>7} {'SD':>7} {'n':>4} {'Empirical':>10}")
    for skill, row in player.summary().items():
        empirical = row["empirical_rate"]
        label = "prior only" if empirical is None else f"{empirical:.3f}"
        print(f"{skill:<15} {row['posterior_mean']:7.3f} {row['posterior_std']:7.3f}"
              f" {row['assessed_sessions']:4} {label:>10}")


if __name__ == "__main__":
    demo()
