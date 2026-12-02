import re
from copy import deepcopy


DEFAULT_THRESHOLDS = {
    "soil_ph": {
        "low": 6.0,
        "high": 8.5,
        "source": "Broad configured screening range; no crop-specific validity claimed",
    },
    "soil_ec": {
        "high": 1.0,
        "unit": "dS/m",
        "source": "Existing AGROGUARD demonstration threshold",
    },
    "water_ph": {
        "low": 6.5,
        "high": 8.5,
        "source": "Existing configured WHO monitoring range",
    },
    "dissolved_oxygen": {
        "low": 5.0,
        "unit": "mg/L",
        "source": "Existing configured pond-monitoring threshold",
    },
    "nitrate": {
        "high": 50.0,
        "unit": "mg/L",
        "source": "Existing configured WHO nitrate reference",
    },
    "ammonia": {
        "high": 0.5,
        "unit": "mg/L",
        "source": "Existing configured aquatic reference",
    },
    "turbidity": {
        "high": 50.0,
        "unit": "NTU",
        "source": "Configurable internal screening threshold; validate locally",
    },
}


def _reading_reply(sentence: str, source: str) -> str:
    return sentence + f"\n\nSource: {source}."


def answer_pond_question(question: str) -> str | None:
    """Answer a pond or soil reading from the ranges this app already checks."""
    text = re.sub(r"[^a-z0-9]+", " ", question.lower())
    pond = bool(re.search(r"\b(pond|fish|aquaculture)\b", text))
    if pond and re.search(r"\bph\b", text):
        low = DEFAULT_THRESHOLDS["water_ph"]["low"]
        high = DEFAULT_THRESHOLDS["water_ph"]["high"]
        low_text = f"{low:g}"
        high_text = f"{high:g}"
        return _reading_reply(
            (
                f"For fish farming, keep a pond between pH {low_text} and {high_text}. "
                "AgroGuard uses that range when it checks pond water. "
                "Measure the pond you have, because the fish and the water can change the best value."
            ),
            f"AgroGuard pond check, pH {low_text}–{high_text}",
        )
    if pond and (
        "dissolved oxygen" in text
        or (
            re.search(r"\boxygen\b", text)
            and re.search(r"\b(level|levels|concentration|need|needs|low|high|safe)\b", text)
        )
    ):
        low = DEFAULT_THRESHOLDS["dissolved_oxygen"]["low"]
        unit = DEFAULT_THRESHOLDS["dissolved_oxygen"]["unit"]
        return _reading_reply(
            (
                f"For a fish pond, keep dissolved oxygen at or above {low:g} {unit}. "
                "AgroGuard treats a lower reading as too low for the pond check. "
                "Measure the pond you have, because temperature and the fish change the oxygen."
            ),
            f"AgroGuard pond check, dissolved oxygen at least {low:g} {unit}",
        )
    if pond and re.search(r"\bnitrate\b", text):
        high = DEFAULT_THRESHOLDS["nitrate"]["high"]
        unit = DEFAULT_THRESHOLDS["nitrate"]["unit"]
        return _reading_reply(
            (
                f"For a fish pond, AgroGuard flags nitrate above {high:g} {unit} as high. "
                "A lower reading is inside the pond check. "
                "Measure the pond you have before you change how it is fertilized or stocked."
            ),
            f"AgroGuard pond check, nitrate up to {high:g} {unit}",
        )
    if pond and re.search(r"\bammonia\b", text):
        high = DEFAULT_THRESHOLDS["ammonia"]["high"]
        unit = DEFAULT_THRESHOLDS["ammonia"]["unit"]
        return _reading_reply(
            (
                f"For a fish pond, AgroGuard flags ammonia above {high:g} {unit} as high. "
                "Measure the pond you have, because feeding and temperature change ammonia."
            ),
            f"AgroGuard pond check, ammonia up to {high:g} {unit}",
        )
    if pond and re.search(r"\bprepar", text):
        return _reading_reply(
            (
                "Before you stock a fish pond, check the water. "
                "Keep the pond between pH 6.5 and 8.5, dissolved oxygen at or above 5 mg/L, "
                "nitrate at or below 50 mg/L, and ammonia at or below 0.5 mg/L. "
                "Measure the pond you have before the fish go in."
            ),
            "AgroGuard pond check",
        )
    if pond and re.search(r"\bturbidity\b", text):
        high = DEFAULT_THRESHOLDS["turbidity"]["high"]
        unit = DEFAULT_THRESHOLDS["turbidity"]["unit"]
        return _reading_reply(
            (
                f"For a fish pond, AgroGuard flags turbidity above {high:g} {unit} as high. "
                "This is a screening check. Confirm it for the pond you have."
            ),
            f"AgroGuard pond check, turbidity up to {high:g} {unit}",
        )
    if (
        re.search(r"\bsoil\b", text)
        and re.search(r"\bph\b", text)
        and re.search(r"\b(should|ideal|best|good|range|recommended|keep)\b", text)
    ):
        low = DEFAULT_THRESHOLDS["soil_ph"]["low"]
        high = DEFAULT_THRESHOLDS["soil_ph"]["high"]
        low_text = f"{low:g}"
        high_text = f"{high:g}"
        return _reading_reply(
            (
                f"For most crops, keep soil between pH {low_text} and {high_text}. "
                "AgroGuard uses that range when it checks a soil reading. "
                "A crop can still prefer a narrower range, so check the crop you grow."
            ),
            f"AgroGuard soil check, pH {low_text}–{high_text}",
        )
    return None


def generate_recommendations(
    soil_ph: float | None = None,
    soil_ec: float | None = None,
    water_ph: float | None = None,
    dissolved_oxygen: float | None = None,
    nitrate: float | None = None,
    ammonia: float | None = None,
    turbidity: float | None = None,
    fertilizer_usage: float | None = None,
    fertilizer_unit: str | None = None,
    thresholds: dict | None = None,
) -> list[dict]:
    configured = deepcopy(DEFAULT_THRESHOLDS)
    if thresholds:
        for name, values in thresholds.items():
            configured.setdefault(name, {}).update(values)
    recommendations = []

    if soil_ph is not None:
        low = configured["soil_ph"]["low"]
        high = configured["soil_ph"]["high"]
        if soil_ph < low:
            recommendations.append({
                "domain": "Soil",
                "level": "Review",
                "recommendation": f"The entered pH is below the configured broad lower limit ({low}). Verify soil sampling and seek local crop-specific advice.",
                "source": configured["soil_ph"]["source"],
                "assumption": "Screening range only; not a universal liming prescription",
            })
        elif soil_ph > high:
            recommendations.append({
                "domain": "Soil",
                "level": "Review",
                "recommendation": f"The entered pH is above the configured broad upper limit ({high}). Verify sampling and consult local agronomic advice.",
                "source": configured["soil_ph"]["source"],
                "assumption": "Screening range only; crop and soil context required",
            })
        else:
            recommendations.append({
                "domain": "Soil",
                "level": "Monitor",
                "recommendation": f"Entered soil pH is inside the configured {low}–{high} monitoring range.",
                "source": configured["soil_ph"]["source"],
                "assumption": "Does not establish overall fertility or crop suitability",
            })

    if soil_ec is not None and soil_ec > configured["soil_ec"]["high"]:
        recommendations.append({
            "domain": "Soil",
            "level": "High",
            "recommendation": f"Electrical conductivity is above {configured['soil_ec']['high']} dS/m.",
            "source": configured["soil_ec"]["source"],
            "assumption": "Check sensor calibration and crop/soil context",
        })

    if water_ph is not None:
        low = configured["water_ph"]["low"]
        high = configured["water_ph"]["high"]
        if water_ph < low or water_ph > high:
            recommendations.append({
                "domain": "Pond",
                "level": "High",
                "recommendation": f"Pond pH is outside the configured {low}–{high} range. Re-test and inspect inflow and pond management.",
                "source": configured["water_ph"]["source"],
                "assumption": "Species-, aquaculture-, and location-specific limits may differ",
            })

    if dissolved_oxygen is not None and dissolved_oxygen < configured["dissolved_oxygen"]["low"]:
        recommendations.append({
            "domain": "Pond",
            "level": "High",
            "recommendation": f"Dissolved oxygen is below {configured['dissolved_oxygen']['low']} mg/L. Re-check immediately and inspect aeration, temperature and organic loading.",
            "source": configured["dissolved_oxygen"]["source"],
            "assumption": "Immediate follow-up screening threshold",
        })

    if nitrate is not None and nitrate > configured["nitrate"]["high"]:
        recommendations.append({
            "domain": "Pond",
            "level": "High",
            "recommendation": f"Nitrate is above {configured['nitrate']['high']} mg/L.",
            "source": configured["nitrate"]["source"],
            "assumption": "Configured generic reference; verify laboratory method and local limit",
        })

    if ammonia is not None and ammonia > configured["ammonia"]["high"]:
        recommendations.append({
            "domain": "Pond",
            "level": "High",
            "recommendation": f"Ammonia is above {configured['ammonia']['high']} mg/L.",
            "source": configured["ammonia"]["source"],
            "assumption": "Species and exposure context can change interpretation",
        })

    if turbidity is not None and turbidity > configured["turbidity"]["high"]:
        recommendations.append({
            "domain": "Pond",
            "level": "Review",
            "recommendation": f"Turbidity is above the configurable {configured['turbidity']['high']} NTU screening limit.",
            "source": configured["turbidity"]["source"],
            "assumption": "This is not a universal aquatic standard",
        })

    if fertilizer_usage is not None and fertilizer_usage > 300:
        recommendations.append({
            "domain": "Soil / Fertilizer",
            "level": "Review",
            "recommendation": "Entered fertilizer quantity exceeds 300 kg/ha in the existing internal monitoring screen.",
            "source": "Existing AGROGUARD configurable internal screening threshold",
            "assumption": "Compare against crop-, soil-, and jurisdiction-specific approved rates",
            "unit": fertilizer_unit,
        })

    if not recommendations:
        recommendations.append({
            "domain": "General",
            "level": "Monitor",
            "recommendation": "No configured threshold was exceeded. Continue documented, repeated monitoring.",
        })
    return recommendations
