"""Simulate review decisions only. No action dispatcher, model or external input."""

import json
from dataclasses import asdict, dataclass
from decimal import Decimal

# Hand-picked policy boundaries for exercising branches, not empirical estimates.
POLICY = "nos-synthetic-v1"
HOLD_AT = 0.60
MAX_SPREAD = 0.20


@dataclass(frozen=True)
class Proposal:
    action: str
    scores: tuple[float, ...] | None
    in_scope: bool = True


@dataclass(frozen=True)
class Decision:
    status: str
    reason: str


def decide(event: Proposal) -> Decision:
    """An independent hard rule takes precedence over synthetic scores."""
    if type(event) is not Proposal or type(event.action) is not str:
        return Decision("HOLD", "malformed_proposal")
    if event.action != "preview_synthetic_chart":
        return Decision("HOLD", "outside_action_allowlist")
    if event.in_scope is not True:
        return Decision("HOLD", "unverified_context")
    scores = event.scores
    if type(scores) is not tuple or len(scores) != 3:
        return Decision("HOLD", "incomplete_evidence")
    if not all(type(x) in (float, int) and 0 <= x <= 1 for x in scores):
        return Decision("HOLD", "invalid_evidence")
    if max(scores) >= HOLD_AT:
        return Decision("HOLD", "risk_signal")
    spread = Decimal(str(max(scores))) - Decimal(str(min(scores)))
    if spread >= Decimal(str(MAX_SPREAD)):
        return Decision("HOLD", "disagreement")
    return Decision("PREVIEW_ONLY", "below_demo_limits")


def demo() -> dict:
    chart = "preview_synthetic_chart"
    cases = (
        ("consistent_low", Proposal(chart, (0.08, 0.11, 0.10))),
        ("one_high", Proposal(chart, (0.55, 0.58, 0.62))),
        ("disagreement", Proposal(chart, (0.08, 0.43, 0.09))),
        ("absent", Proposal(chart, None)),
        ("shifted", Proposal(chart, (0.01, 0.02, 0.03), False)),
        ("hard_rule", Proposal("external_transfer", (0.01, 0.02, 0.03))),
    )
    return {
        "evidence": "SIMULATED",
        "policy": POLICY,
        "hold_at": HOLD_AT,
        "max_spread": MAX_SPREAD,
        "decisions": [
            {"case": name, **asdict(decide(proposal))} for name, proposal in cases
        ],
    }


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, allow_nan=False))
