"""Functions that turn a steel composition into predicted properties."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

FOLDER = Path(__file__).parent
LEVELS = ["high", "medium", "low"]
TARGETS = {
    "uts_mpa": "Tensile strength (MPa)",
    "yield_mpa": "Yield strength (MPa)",
    "elongation_pct": "Elongation (%)",
    "brinell": "Brinell hardness",
}


def load_models():
    return joblib.load(FOLDER / "models" / "steel_models.joblib")


def load_info():
    """Confidence limits, element ranges per family and test scores."""
    return json.loads((FOLDER / "models" / "model_info.json").read_text(encoding="utf-8"))


def tree_spread(pipeline, X):
    """How much the trees disagree about each row (standard deviation)."""
    prepared = pipeline.named_steps["prepare"].transform(X)
    return np.std([tree.predict(prepared) for tree in pipeline.named_steps["model"].estimators_], axis=0)


def make_alloy(composition, family, condition, elements):
    """Turn {"C": 0.2, "Mn": 1.0, ...} into a one-row table. Iron fills the rest up to 100%."""
    others = {el: float(composition.get(el, 0)) for el in elements if el != "Fe"}
    iron = 100 - sum(others.values())
    if iron < 0:
        raise ValueError("The elements add up to more than 100%.")
    return pd.DataFrame([{"Fe": iron, **others, "family": family, "condition": condition}])


def predict(alloy, bundle, info):
    """Predict all four properties for a one-row table made by make_alloy."""
    rows = []
    for target, label in TARGETS.items():
        limits = info["confidence"][target]
        model = bundle["models"][target]
        level = LEVELS[int(np.digitize(tree_spread(model, alloy)[0], limits["limits"]))]
        rows.append({
            "property": label,
            "prediction": model.predict(alloy)[0],
            "plus_minus": limits["error_80"][level],
            "confidence": level,
        })
    return pd.DataFrame(rows)


def outside_range(row, info):
    """Elements that are higher than in any training alloy of the same family."""
    highest = info["highest_by_family"][row["family"]]
    return [el for el, limit in highest.items() if row[el] > limit]


def get_warnings(alloy, info):
    """Plain-language reasons to distrust a prediction."""
    row = alloy.iloc[0]
    messages = []
    high = outside_range(row, info)
    if high:
        messages.append(f"More {', '.join(high)} than in any {row['family']} alloy the model learned from, "
                        "so the prediction may be far off.")
    if row["family"] == "maraging":
        messages.append("The model is not reliable for maraging and other ultra-high-strength steels.")
    if row["Fe"] < 50:
        messages.append("Less than half of this alloy is iron. The model was built for steels and cast irons.")
    if row["family"] in ("stainless", "cast stainless") and row["Cr"] < 10.5:
        messages.append("Stainless steels normally contain at least 10.5% chromium. Check the family or the chromium value.")
    return messages
