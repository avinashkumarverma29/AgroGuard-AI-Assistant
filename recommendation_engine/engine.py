from pathlib import Path
import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RULE_FILE = ROOT / "recommendation_engine" / "reference_rules.csv"

REQUIRED_COLUMNS = [
    "domain", "parameter", "unit", "scope",
    "lower_limit", "upper_limit",
    "source_name", "source_url",
    "action_below", "action_above",
]

def load_rules():
    if not RULE_FILE.exists():
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    try:
        rules = pd.read_csv(RULE_FILE)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise ValueError(f"Reference-rule file could not be parsed: {exc}") from exc
    missing = set(REQUIRED_COLUMNS) - set(rules.columns)
    if missing:
        raise ValueError(f"Reference rules missing columns: {sorted(missing)}")
    return rules

def evaluate_measurement(domain, parameter, value, unit, scope, rules=None):
    if rules is None:
        rules = load_rules()

    result = {
        "domain": domain,
        "parameter": parameter,
        "observed_value": value,
        "unit": unit,
        "scope": scope,
        "status": None,
        "recommendation": None,
        "source_name": None,
        "source_url": None,
        "evidence_type": "Rule-based advisory",
    }

    if value is None or pd.isna(value):
        result.update(
            status="MISSING_MEASUREMENT",
            recommendation="Collect a valid measurement before interpretation."
        )
        return result

    try:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError
    except (TypeError, ValueError):
        result.update(
            status="INVALID_MEASUREMENT",
            recommendation="Check the value and its measurement unit."
        )
        return result

    if rules.empty:
        result.update(
            status="REFERENCE_REQUIRED",
            recommendation="No approved reference rules are configured."
        )
        return result

    mask = (
        rules["domain"].astype(str).str.casefold().eq(str(domain).casefold())
        & rules["parameter"].astype(str).str.casefold().eq(str(parameter).casefold())
        & rules["unit"].astype(str).str.casefold().eq(str(unit).casefold())
        & rules["scope"].astype(str).str.casefold().eq(str(scope).casefold())
    )
    matches = rules.loc[mask]

    if len(matches) == 0:
        result.update(
            status="REFERENCE_REQUIRED",
            recommendation="No matching domain-, unit- and scope-specific rule exists."
        )
        return result

    if len(matches) != 1:
        result.update(
            status="AMBIGUOUS_RULE",
            recommendation="More than one rule matches; review the reference table."
        )
        return result

    rule = matches.iloc[0]
    source = str(rule["source_name"]).strip()
    url = str(rule["source_url"]).strip()
    if not source or source.casefold() == "nan" or not url or url.casefold() == "nan":
        result.update(
            status="INVALID_REFERENCE_RULE",
            recommendation="The reference source is incomplete."
        )
        return result

    lower = pd.to_numeric(pd.Series([rule["lower_limit"]]), errors="coerce").iloc[0]
    upper = pd.to_numeric(pd.Series([rule["upper_limit"]]), errors="coerce").iloc[0]
    if pd.isna(lower) and pd.isna(upper):
        result.update(
            status="INVALID_REFERENCE_RULE",
            recommendation="At least one valid numerical limit is required."
        )
        return result
    if not pd.isna(lower) and not pd.isna(upper) and lower > upper:
        result.update(
            status="INVALID_REFERENCE_RULE",
            recommendation="Lower limit cannot be greater than upper limit."
        )
        return result

    result["source_name"] = source
    result["source_url"] = url

    if not pd.isna(lower) and number < lower:
        result["status"] = "BELOW_CONFIGURED_RANGE"
        action = str(rule["action_below"]).strip()
        result["recommendation"] = action if action and action.casefold() != "nan" else (
            "Verify the result and consult a qualified domain expert."
        )
    elif not pd.isna(upper) and number > upper:
        result["status"] = "ABOVE_CONFIGURED_RANGE"
        action = str(rule["action_above"]).strip()
        result["recommendation"] = action if action and action.casefold() != "nan" else (
            "Verify the result and consult a qualified domain expert."
        )
    else:
        result["status"] = "WITHIN_CONFIGURED_RANGE"
        result["recommendation"] = (
            "Within this configured reference range; this alone does not establish "
            "overall soil or pond health."
        )
    return result
