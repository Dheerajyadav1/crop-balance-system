"""Read-only CSV profiling; run from any directory with Python and NumPy."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def profile(path, target):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        columns = reader.fieldnames
    result = {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
              "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": len(rows),
              "column_count": len(columns), "columns": {},
              "exact_duplicate_count": len(rows) - len({tuple(r.values()) for r in rows}),
              "categories": {}, "invalid_records": {}}
    numeric = {}
    for col in columns:
        values = [r[col] for r in rows]
        missing = sum(v.strip().lower() in ("", "nan", "null", "na", "none") for v in values)
        entry = {"missing_count": missing, "missing_percent": missing / len(rows) * 100}
        try:
            array = np.array([float(v) if v.strip().lower() not in ("", "nan", "null", "na", "none") else np.nan for v in values])
        except ValueError:
            entry["inferred_dtype"] = "string"
            entry["unique_count"] = len(set(values))
        else:
            numeric[col] = array
            finite = array[np.isfinite(array)]
            entry["inferred_dtype"] = "integer" if len(finite) and np.all(finite == np.floor(finite)) else "float"
            entry["nonfinite_nonmissing_count"] = int(np.isinf(array).sum())
            q = np.quantile(finite, [0, .25, .5, .75, 1])
            entry["distribution"] = dict(zip(["min", "q25", "median", "q75", "max"], q.tolist()))
            entry["distribution"].update(mean=float(finite.mean()), std_population=float(finite.std()))
            low, high = q[1] - 1.5*(q[3]-q[1]), q[3] + 1.5*(q[3]-q[1])
            entry["iqr_outlier_count"] = int(((finite < low) | (finite > high)).sum())
            invalid = ~np.isfinite(array)
            if col == "soil_ph":
                invalid |= (array < 0) | (array > 14)
            elif col == "irrigation_pct":
                invalid |= (array < 0) | (array > 100)
            elif col == "rainy_days":
                invalid |= (array < 0) | (array > 366)
            elif col == "year":
                invalid |= (array != np.floor(array)) | (array < 1900) | (array > 2026)
            elif col not in ("avg_temp_C", "temperature_celsius"):
                invalid |= array < 0
            result["invalid_records"][col] = {"count": int(invalid.sum()), "csv_rows_first_20": (np.flatnonzero(invalid)[:20]+2).tolist()}
        result["columns"][col] = entry
    for col in ("crop", "season", "state", "year"):
        result["categories"][col] = dict(sorted(Counter(r[col] for r in rows).items())) if col in columns else None
    result["year_range"] = [int(np.nanmin(numeric["year"])), int(np.nanmax(numeric["year"]))]
    result["target"] = {"column": target, "distribution": result["columns"][target]["distribution"]}
    result["pearson_correlations"] = {}
    for col, array in numeric.items():
        result["pearson_correlations"][col] = {}
        for other, second in numeric.items():
            valid = np.isfinite(array) & np.isfinite(second)
            value = float(np.corrcoef(array[valid], second[valid])[0, 1]) if valid.sum() > 1 and array[valid].std() and second[valid].std() else None
            result["pearson_correlations"][col][other] = value
    if "optimal_requirements" in columns:
        ratio = numeric[target] / numeric["production_million_tonnes"]
        result["target_to_production_ratio"] = {"min": float(ratio.min()), "median": float(np.median(ratio)), "max": float(ratio.max())}
        result["production_area_yield_consistency"] = {"median_absolute_difference": float(np.median(np.abs(numeric["production_million_tonnes"] - numeric["area_million_hectares"] * numeric["yield_tonnes_per_hectare"]))) }
        result["target_provenance"] = "Unverified: repository contains no source citation, data dictionary, or target-generation code. Correlation does not establish provenance."
    return result


if __name__ == "__main__":
    report = {"method": "All rows; CSV lexical missing markers; inferred numeric types; population SD; linear quantiles; pairwise finite Pearson correlation; pooled 1.5 IQR outliers are review flags, not errors. Range rules are screening checks, not full agronomic validation.",
              "datasets": [profile(ROOT / "app/data/final_data.csv", "optimal_requirements"), profile(ROOT / "app/data/production_data.csv", "yield_t_per_ha")]}
    destination = ROOT / "reports/dataset_profile.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for item in report["datasets"]:
        print(item["path"], item["rows"], item["column_count"], item["year_range"], "duplicates", item["exact_duplicate_count"])
        print("Categories:", item["categories"])
