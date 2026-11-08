
from security.policy_gateway import PolicyGateway


def test_explicit_read_only_capability_allows():
    decision = PolicyGateway().decide(
        read_only=True,
        requires_approval=False,
    )

    assert decision.status == "ALLOW"


def test_non_read_only_tool_requires_review():
    decision = PolicyGateway().decide(
        read_only=False,
        requires_approval=True,
    )

    assert decision.status == "REVIEW"


def test_read_only_tool_requiring_approval_requires_review():
    decision = PolicyGateway().decide(
        read_only=True,
        requires_approval=True,
    )

    assert decision.status == "REVIEW"


def test_hard_violation_always_blocks():
    decision = PolicyGateway().decide(
        hard_violation=True,
        read_only=True,
        requires_approval=False,
    )

    assert decision.status == "BLOCK"


def test_invalid_hard_violation_fails_closed():
    decision = PolicyGateway().decide(
        hard_violation=1,
        read_only=True,
        requires_approval=False,
    )

    assert decision.status == "BLOCK"


def test_invalid_capability_fails_closed():
    decision = PolicyGateway().decide(
        read_only="yes",
        requires_approval=False,
    )

    assert decision.status == "BLOCK"
