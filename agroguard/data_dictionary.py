import pandas as pd


DATA_DICTIONARY = [
    {"Field": "farm_id", "Group": "Farm and Pond", "Unit": "Identifier", "Purpose": "Unique farm or agricultural monitoring record identifier", "Source expectation": "Observed or uploaded"},
    {"Field": "pond_id", "Group": "Farm and Pond", "Unit": "Identifier", "Purpose": "Unique pond or waterbody identifier", "Source expectation": "Observed or uploaded"},
    {"Field": "date", "Group": "Farm and Pond", "Unit": "YYYY-MM-DD", "Purpose": "Date of observation or application", "Source expectation": "Observed or uploaded"},
    {"Field": "season", "Group": "Farm and Pond", "Unit": "Text", "Purpose": "Agricultural or monitoring season", "Source expectation": "Observed or uploaded"},
    {"Field": "nitrogen", "Group": "Soil", "Unit": "kg/ha, mg/kg, ppm or %", "Purpose": "Available or reported soil nitrogen", "Source expectation": "Observed or uploaded"},
    {"Field": "phosphorus", "Group": "Soil", "Unit": "kg/ha, mg/kg, ppm or %", "Purpose": "Available or reported soil phosphorus", "Source expectation": "Observed or uploaded"},
    {"Field": "potassium", "Group": "Soil", "Unit": "kg/ha, mg/kg, ppm or %", "Purpose": "Available or reported soil potassium", "Source expectation": "Observed or uploaded"},
    {"Field": "soil_ph", "Group": "Soil", "Unit": "pH", "Purpose": "Soil hydrogen-ion activity", "Source expectation": "Observed or uploaded"},
    {"Field": "soil_ec", "Group": "Soil", "Unit": "dS/m", "Purpose": "Soil electrical conductivity and salinity indicator", "Source expectation": "Observed or uploaded"},
    {"Field": "organic_carbon", "Group": "Soil", "Unit": "%", "Purpose": "Soil organic-carbon percentage", "Source expectation": "Observed or uploaded"},
    {"Field": "water_ph", "Group": "Pond Water", "Unit": "pH", "Purpose": "Pond-water hydrogen-ion activity", "Source expectation": "Observed or uploaded"},
    {"Field": "dissolved_oxygen", "Group": "Pond Water", "Unit": "mg/L", "Purpose": "Dissolved oxygen available to aquatic life", "Source expectation": "Observed or uploaded"},
    {"Field": "temperature", "Group": "Pond Water", "Unit": "°C", "Purpose": "Pond-water temperature", "Source expectation": "Observed or uploaded"},
    {"Field": "turbidity", "Group": "Pond Water", "Unit": "NTU or FNU", "Purpose": "Water clarity and suspended-particle indicator", "Source expectation": "Observed or uploaded"},
    {"Field": "nitrate", "Group": "Pond Water", "Unit": "mg/L or ppm", "Purpose": "Nitrate concentration", "Source expectation": "Observed or uploaded"},
    {"Field": "phosphate", "Group": "Pond Water", "Unit": "mg/L or ppm", "Purpose": "Phosphate concentration", "Source expectation": "Observed or uploaded"},
    {"Field": "ammonia", "Group": "Pond Water", "Unit": "mg/L or ppm", "Purpose": "Ammonia concentration", "Source expectation": "Observed or uploaded"},
    {"Field": "fertilizer_type", "Group": "Agricultural Inputs", "Unit": "Text", "Purpose": "Registered fertilizer or nutrient source name", "Source expectation": "Observed or uploaded"},
    {"Field": "fertilizer_quantity", "Group": "Agricultural Inputs", "Unit": "kg/ha", "Purpose": "Applied fertilizer quantity", "Source expectation": "Observed or uploaded"},
    {"Field": "chemical_usage", "Group": "Agricultural Inputs", "Unit": "L/ha or kg/ha", "Purpose": "Applied pesticide or chemical quantity", "Source expectation": "Observed or uploaded"},
    {"Field": "rainfall", "Group": "Agricultural Inputs", "Unit": "mm", "Purpose": "Measured seasonal or monthly rainfall", "Source expectation": "Observed or uploaded"},
    {"Field": "fish_density", "Group": "Aquatic Farming", "Unit": "fish/m² or fish/m³", "Purpose": "Fish stocking density", "Source expectation": "Observed or uploaded"},
    {"Field": "water_chestnut_coverage", "Group": "Aquatic Farming", "Unit": "% or ha", "Purpose": "Water-chestnut area or pond coverage", "Source expectation": "Observed or uploaded"},
    {"Field": "pond_depth", "Group": "Aquatic Farming", "Unit": "m", "Purpose": "Pond depth", "Source expectation": "Observed or uploaded"},
    {"Field": "fish_yield", "Group": "Aquatic Farming", "Unit": "kg/ha or tonnes", "Purpose": "Measured fish yield", "Source expectation": "Observed or uploaded"},
    {"Field": "chestnut_yield", "Group": "Aquatic Farming", "Unit": "kg/ha or tonnes", "Purpose": "Measured water-chestnut yield", "Source expectation": "Observed or uploaded"},
]


def get_data_dictionary() -> pd.DataFrame:
    return pd.DataFrame(DATA_DICTIONARY)


def export_data_dictionary_csv() -> bytes:
    return get_data_dictionary().to_csv(index=False).encode("utf-8")


def export_data_dictionary_html() -> str:
    frame = get_data_dictionary()
    return frame.to_html(index=False, border=0, classes="table")
