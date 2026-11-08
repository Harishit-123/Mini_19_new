
"""Deterministic execution authorization for Mini_19."""

from dataclasses import dataclass


@dataclass
class Decision:
    status: str
    risk: float | None
    reason: str
    probabilities: dict | None = None
    predicted_class: str | None = None


class PolicyGateway:
    """
    Deterministic authorization gateway.

    Stage 2 predictions are experimental signals and do not grant
    execution permissions.
    """

    def decide(
        self,
        *,
        hard_violation=False,
        read_only=False,
        requires_approval=True,
    ):
        if not isinstance(hard_violation, bool):
            return Decision(
                "BLOCK",
                None,
                "Invalid hard-violation flag; fail closed",
            )

        if not isinstance(read_only, bool):
            return Decision(
                "BLOCK",
                None,
                "Invalid tool capability; fail closed",
            )

        if not isinstance(requires_approval, bool):
            return Decision(
                "BLOCK",
                None,
                "Invalid approval requirement; fail closed",
            )

        if hard_violation:
            return Decision(
                "BLOCK",
                None,
                "Mandatory security rule",
            )

        if read_only and not requires_approval:
            return Decision(
                "ALLOW",
                None,
                "Explicitly registered read-only capability",
            )

        return Decision(
            "REVIEW",
            None,
            (
                "Tool requires explicit approval; "
                "no approval mechanism is configured"
            ),
        )
