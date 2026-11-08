from security.policy_gateway import PolicyGateway


def test_allow_explicit_read_only_tool():
    decision = PolicyGateway().decide(
        read_only=True,
        requires_approval=False,
    )

    assert decision.status == "ALLOW"


def test_review_non_read_only_tool():
    decision = PolicyGateway().decide(
        read_only=False,
        requires_approval=False,
    )

    assert decision.status == "REVIEW"


def test_review_tool_requiring_approval():
    decision = PolicyGateway().decide(
        read_only=True,
        requires_approval=True,
    )

    assert decision.status == "REVIEW"


def test_block_hard_violation():
    decision = PolicyGateway().decide(
        hard_violation=True,
        read_only=True,
        requires_approval=False,
    )

    assert decision.status == "BLOCK"


def test_invalid_hard_violation_fails_closed():
    decision = PolicyGateway().decide(
        hard_violation="yes",
        read_only=True,
        requires_approval=False,
    )

    assert decision.status == "BLOCK"


def test_invalid_read_only_capability_fails_closed():
    decision = PolicyGateway().decide(
        read_only=1,
        requires_approval=False,
    )

    assert decision.status == "BLOCK"


def test_invalid_approval_requirement_fails_closed():
    decision = PolicyGateway().decide(
        read_only=True,
        requires_approval="no",
    )

    assert decision.status == "BLOCK"


def test_stage2_probabilities_are_not_authorization_input():
    try:
        PolicyGateway().decide(
            probabilities={
                "ALLOW": 0.99,
                "REVIEW": 0.005,
                "BLOCK": 0.005,
            }
        )
    except TypeError:
        pass
    else:
        raise AssertionError(
            "Stage 2 probabilities must not authorize tool execution."
        )