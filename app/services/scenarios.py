"""Pure scenario arithmetic shared by single-crop previews and multi-crop simulation."""
import math


def evaluate_scenario(crop, season, year, area, requirement, predicted_yield, existing_supply, balance_system):
    """Return a detailed alternative and the unchanged legacy balance response.

    Inputs are already scoped by the caller. This function has no storage access.
    """
    for name, value in (("area", area), ("requirement", requirement),
                        ("yield", predicted_yield), ("registered supply", existing_supply)):
        if not math.isfinite(value) or value < 0 or (name == "area" and value == 0):
            raise ValueError(f"Invalid {name}")
    production = predicted_yield * area
    total = existing_supply + production
    if not math.isfinite(production) or not math.isfinite(total):
        raise ValueError("Projected production exceeds the supported numerical range")
    legacy = balance_system.calculate_balance(crop, area, requirement, total)
    decision = legacy[0]
    result = {
        "crop": crop, "season": season, "year": year, "area_hectares": area,
        "predicted_yield_T_per_ha": predicted_yield,
        "estimated_production_T": production,
        "requirement_forecast_MT": requirement,
        "existing_registered_supply_T": existing_supply,
        "projected_total_supply_T": total,
        "supply_demand_ratio": decision["balance_ratio"],
        "surplus_deficit_MT": total / 1_000_000 - requirement,
        "classification": decision["classification"], "recommendation": decision["action"],
        "urgency": decision["urgency"], "explanation": decision["message"],
    }
    return result, legacy
