from app import build_checkout_summary


def test_build_checkout_summary() -> None:
    summary = build_checkout_summary(
        [
            {"price": 20.0, "quantity": 2},
            {"price": 5.0, "quantity": 1},
        ]
    )

    assert summary == {
        "item_count": 2,
        "subtotal": 45.0,
        "tax": 3.6,
        "total": 48.6,
    }
