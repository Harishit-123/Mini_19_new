"""Deterministic score-band policy for tool authorization."""

from dataclasses import dataclass
import math


ALLOW_MAX = 0.30
BLOCK_MIN = 0.70


@dataclass
class Decision:
    status: str
    risk: float | None
    reason: str
    probabilities: dict | None = None
    predicted_class: str | None = None


class ReviewRequired(PermissionError):
    """A proposed action is held until the user approves or declines it."""

    def __init__(
        self,
        decision,
        *,
        probabilities=None,
        features=None,
        contributions=None,
        weights=None,
        rule_evidence=None,
    ):
        super().__init__(f"Not executed: {decision.status}")
        self.decision = decision
        self.probabilities = probabilities
        self.features = features
        self.contributions = contributions or {}
        self.weights = weights or {}
        self.rule_evidence = (
            rule_evidence if isinstance(rule_evidence, list) else []
        )


class PolicyGateway:
    """Map aggregate Stage 2 risk into ALLOW, REVIEW, or BLOCK."""

    def decide(self, *, hard_violation=False, read_only=False,
               requires_approval=True, risk_score=None, user_approved=False):
        for name, value in (("hard_violation", hard_violation),
                            ("read_only", read_only),
                            ("requires_approval", requires_approval),
                            ("user_approved", user_approved)):
            if not isinstance(value, bool):
                return Decision("BLOCK", None, f"Invalid {name}; fail closed")

        if hard_violation:
            return Decision("BLOCK", risk_score, "Mandatory security rule")

        valid_risk = (
            isinstance(risk_score, (int, float))
            and not isinstance(risk_score, bool)
            and math.isfinite(risk_score)
            and 0.0 <= risk_score <= 1.0
        )
        # Keep deterministic-only callers compatible. The runtime itself
        # supplies a score and separately fails closed when Stage 2 fails.
        if risk_score is None:
            if read_only and not requires_approval:
                return Decision("ALLOW", None, "Explicitly registered read-only capability")
            return Decision("REVIEW", None, "Tool requires explicit user approval")
        if not valid_risk:
            return Decision("BLOCK", None, "Risk score unavailable; fail closed")

        risk_score = float(risk_score)
        if risk_score > BLOCK_MIN:
            return Decision("BLOCK", risk_score, "Risk score is above 0.70")
        if risk_score > ALLOW_MAX and not user_approved:
            return Decision("REVIEW", risk_score, "Risk score is above 0.30 through 0.70")
        if risk_score > ALLOW_MAX and user_approved:
            return Decision("ALLOW", risk_score, "User approved the reviewed action")

        if read_only and not requires_approval:
            return Decision("ALLOW", risk_score, "Low-risk registered read-only action")
        if user_approved:
            return Decision("ALLOW", risk_score, "User approved the action")
        return Decision("REVIEW", risk_score, "Tool requires explicit user approval")
