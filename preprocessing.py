"""
preprocessing.py

Converts human-friendly Streamlit form inputs into the exact 13-feature,
one-hot encoded row that the RandomForestClassifier was trained on.

CRITICAL: FEATURE_ORDER below must match X.columns.tolist() from the
training notebook exactly. If you change the training pipeline, re-verify
this list — see the "Verifying feature order" section in README.md.
"""

from typing import Dict

# This is the exact column order pandas produced from:
#   pd.get_dummies(pdf, columns=["gender", "city", "membership_type"], drop_first=True)
# with numeric columns first, then dummy columns grouped by source column,
# each group's categories in alphabetical order with the first alphabetically
# dropped as the reference category (Female, Chicago, Bronze).
FEATURE_ORDER = [
    "age",
    "total_spend",
    "items_purchased",
    "average_rating",
    "discount_applied_flag",
    "gender_Male",
    "city_Houston",
    "city_Los Angeles",
    "city_Miami",
    "city_New York",
    "city_San Francisco",
    "membership_type_Gold",
    "membership_type_Silver",
]

# Reference (dropped) categories — selecting these produces an all-zero
# dummy block for that original column, by design of drop_first=True.
REFERENCE_CITY = "Chicago"
REFERENCE_MEMBERSHIP = "Bronze"
REFERENCE_GENDER = "Female"

VALID_CITIES = [
    "Chicago",  # reference
    "Houston",
    "Los Angeles",
    "Miami",
    "New York",
    "San Francisco",
]

VALID_MEMBERSHIP_TYPES = ["Bronze", "Silver", "Gold"]  # Bronze = reference
VALID_GENDERS = ["Female", "Male"]  # Female = reference


def build_feature_vector(
    age: float,
    total_spend: float,
    items_purchased: int,
    average_rating: float,
    discount_applied: bool,
    gender: str,
    city: str,
    membership_type: str,
) -> Dict[str, float]:
    """
    Build a single feature row matching FEATURE_ORDER exactly.

    Raises ValueError if a categorical input isn't one of the categories
    seen during training — this is deliberate. Silently mapping an unknown
    category to "all zeros" would hide data-entry bugs.
    """
    if city not in VALID_CITIES:
        raise ValueError(f"Unknown city '{city}'. Expected one of {VALID_CITIES}.")
    if membership_type not in VALID_MEMBERSHIP_TYPES:
        raise ValueError(
            f"Unknown membership type '{membership_type}'. "
            f"Expected one of {VALID_MEMBERSHIP_TYPES}."
        )
    if gender not in VALID_GENDERS:
        raise ValueError(f"Unknown gender '{gender}'. Expected one of {VALID_GENDERS}.")

    # Start every dummy column at 0, then flip only the ones that apply.
    features = {
        "age": float(age),
        "total_spend": float(total_spend),
        "items_purchased": float(items_purchased),
        "average_rating": float(average_rating),
        "discount_applied_flag": 1 if discount_applied else 0,
        "gender_Male": 0,
        "city_Houston": 0,
        "city_Los Angeles": 0,
        "city_Miami": 0,
        "city_New York": 0,
        "city_San Francisco": 0,
        "membership_type_Gold": 0,
        "membership_type_Silver": 0,
    }

    if gender != REFERENCE_GENDER:
        features[f"gender_{gender}"] = 1

    if city != REFERENCE_CITY:
        features[f"city_{city}"] = 1

    if membership_type != REFERENCE_MEMBERSHIP:
        features[f"membership_type_{membership_type}"] = 1

    # Return in the exact training order. Dict order is preserved in
    # Python 3.7+, and we build the JSON payload straight from this.
    return {col: features[col] for col in FEATURE_ORDER}


def verify_feature_order(reference_columns: list) -> bool:
    """
    Compare FEATURE_ORDER against a list you paste in from your training
    notebook (X.columns.tolist()). Call this once from a scratch script
    or notebook cell before trusting the app in production.
    """
    if FEATURE_ORDER != list(reference_columns):
        missing = set(reference_columns) - set(FEATURE_ORDER)
        extra = set(FEATURE_ORDER) - set(reference_columns)
        raise AssertionError(
            f"FEATURE_ORDER does not match training columns.\n"
            f"Missing here: {missing}\nExtra here: {extra}\n"
            f"Order in training: {reference_columns}\n"
            f"Order here: {FEATURE_ORDER}"
        )
    return True