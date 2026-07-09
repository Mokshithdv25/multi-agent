from __future__ import annotations

import orders


def build_checkout_summary(items: list[dict[str, float]]) -> dict[str, float | int]:
    subtotal = orders.calculate_total(items)
    tax = round(subtotal * 0.08, 2)
    return {
        "item_count": len(items),
        "subtotal": subtotal,
        "tax": tax,
        "total": round(subtotal + tax, 2),
    }
