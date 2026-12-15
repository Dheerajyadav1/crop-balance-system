"""Illustrative balance of registered supply and an unverified requirement target."""
import math


class SupplyDemandBalanceSystem:
    def __init__(self, demand_model, supply_model):
        self.demand_model = demand_model
        self.supply_model = supply_model

    def calculate_balance(self, crop, area, demand_forecast, supply_forecast):
        for name, value in (("area", area), ("demand", demand_forecast), ("supply", supply_forecast)):
            if not math.isfinite(value) or value < 0 or (name == "area" and value == 0):
                raise ValueError(f"{name} must be finite and {'positive' if name == 'area' else 'nonnegative'}")
        difference = supply_forecast / 1_000_000 - demand_forecast
        ratio = supply_forecast / 1_000_000 / demand_forecast if demand_forecast else None
        if ratio is not None and not math.isfinite(ratio):
            raise ValueError("Supply-demand ratio is outside the supported numerical range")
        if demand_forecast == 0:
            classification = "no_requirement" if supply_forecast == 0 else "supply_without_requirement"
            action = "Maintain Current" if supply_forecast == 0 else "Change/Reduce Cultivation"
            urgency = "Low" if supply_forecast == 0 else "High"
            message = "No requirement forecast; ratio is undefined. Review scope and inputs before cultivation decisions."
        elif ratio < .70:
            classification, action, urgency = "severe_shortage", "Increase Cultivation", "High"
        elif ratio < .85:
            classification, action, urgency = "shortage", "Increase Cultivation", "Medium"
        elif ratio < .95:
            classification, action, urgency = "slightly_below", "Maintain Current", "Low"
        elif ratio <= 1.05:
            classification, action, urgency = "balanced", "Maintain Current", "Low"
        elif ratio <= 1.20:
            classification, action, urgency = "slightly_above", "Maintain Current", "Low"
        elif ratio < 1.50:
            classification, action, urgency = "surplus", "Change/Reduce Cultivation", "Medium"
        else:
            classification, action, urgency = "large_surplus", "Change/Reduce Cultivation", "High"
        if demand_forecast:
            message = (f"Illustrative {classification.replace('_', ' ')}: registered supply minus "
                       f"estimated requirement is {difference:.3f} million tonnes. "
                       "Population and geographic scopes are unverified; this is not a market forecast.")
        return [{"crop": crop, "demand_forecast_MT": round(demand_forecast, 2),
                 "supply_forecast_T": round(supply_forecast, 2), "surplus_deficit_MT": round(difference, 2),
                 "area_hectares": area, "balance_ratio": ratio, "classification": classification,
                 "action": action, "urgency": urgency, "message": message}]

    def generate_recommendations(self, balance_results):
        recommendations = {"increase_cultivation": [], "reduce_cultivation": [],
                           "maintain_current": [], "alternative_crops": []}
        groups = {"Increase Cultivation": "increase_cultivation",
                  "Change/Reduce Cultivation": "reduce_cultivation", "Maintain Current": "maintain_current"}
        for result in balance_results:
            group = groups[result["action"]]
            recommendations[group].append({"crop": result["crop"],
                "deficit_surplus": result["surplus_deficit_MT"], "urgency": result["urgency"]})
        # No invented financial incentives or unsupported alternative-crop rankings.
        return recommendations
