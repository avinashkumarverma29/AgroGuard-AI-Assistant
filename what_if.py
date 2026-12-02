import math

VALID_DOMAINS = {"soil", "pond", "farming"}

def compare_measurement(domain, parameter, baseline, scenario, unit):
    if domain not in VALID_DOMAINS:
        raise ValueError("Domain must be soil, pond or farming.")
    if not isinstance(parameter, str) or not parameter.strip():
        raise ValueError("Parameter name is required.")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("Unit is required.")

    try:
        baseline = float(baseline)
        scenario = float(scenario)
    except (TypeError, ValueError):
        raise ValueError("Both values must be numeric.")

    if not math.isfinite(baseline) or not math.isfinite(scenario):
        raise ValueError("Values must be finite numbers.")

    difference = scenario - baseline
    if math.isclose(difference, 0.0, abs_tol=1e-12):
        direction = "unchanged"
    elif difference > 0:
        direction = "increased"
    else:
        direction = "decreased"

    percentage_change = (
        None if baseline == 0
        else difference / abs(baseline) * 100
    )

    return {
        "domain": domain,
        "parameter": parameter.strip(),
        "baseline": baseline,
        "scenario": scenario,
        "unit": unit.strip(),
        "difference": difference,
        "percentage_change": percentage_change,
        "direction": direction,
        "interpretation": (
            "Arithmetic comparison only. This does not predict "
            "environmental, biological or agricultural outcomes."
        ),
    }
