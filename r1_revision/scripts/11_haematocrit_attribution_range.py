"""11. How large is the temperature attribution for haematocrit? (Results)

Question    How many percentage points of haematocrit does the model attribute
            to the 7-day lagged temperature, across participant-visits?
Data in     The visit-level analysis table (to rebuild the Stage 1 feature
            table) and the published Stage 1 SHAP values for haematocrit.
Steps       1. Rebuild the haematocrit feature table exactly as Stage 1 did,
               so each SHAP row lines up with its temperature value.
            2. Take the SHAP value of the 7-day lag feature for every visit.
            3. Report its 5th, 50th and 95th percentiles, and the same
               percentiles of the 7-day lagged temperature for context.
File out    r1_hct_attribution_range.json
Reported    Results ("the temperature attribution for haematocrit at the 7-day
            lag ranged from about -0.3 to +0.3 percentage points, 5th to 95th
            percentile").
"""

import json

import numpy as np

from r1_common import STAGE1_DIR, load_visits, prepare_features_and_target, write_json

LAG = "temp_lag_7d"
PERCENTILES = (5, 50, 95)

visits, biomarkers = load_visits()
X, _, _ = prepare_features_and_target(visits, biomarkers["hematocrit"])

shap_values = np.load(STAGE1_DIR / "hematocrit" / "shap_values.npy")
feature_names = json.load(open(STAGE1_DIR / "hematocrit" / "feature_names.json"))
assert shap_values.shape[0] == len(X), "SHAP rows do not match the rebuilt feature table"

lag_shap = shap_values[:, feature_names.index(LAG)]

result = {
    "n_visits": len(X),
    "percentiles": list(PERCENTILES),
    "shap_lag7_percentage_points": [float(v) for v in np.percentile(lag_shap, PERCENTILES)],
    "temperature_lag7_degrees_c": [float(v) for v in np.percentile(X[LAG], PERCENTILES)],
}
write_json(result, "r1_hct_attribution_range.json")
print(json.dumps(result, indent=2))
