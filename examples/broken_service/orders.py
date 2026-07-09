from __future__ import annotations


def calculate_order_total(items: list[dict[str, float]]) -> float:
    return round(sum(item["price"] * item.get("quantity", 1) for item in items), 2)
