# Export the trained models from ai_engine.py to static/models.js
# so the GitHub Pages version runs the same models in the browser.
# run: python export_models.py
import json
from ai_engine import ai_engine, FEATURE_NAMES

gbr = ai_engine.match_model
trees = []
for est in gbr.estimators_[:, 0]:
    t = est.tree_
    trees.append({
        "f": t.feature.tolist(),
        "t": t.threshold.tolist(),
        "l": t.children_left.tolist(),
        "r": t.children_right.tolist(),
        "v": t.value[:, 0, 0].tolist(),
    })

lr = ai_engine.retention_model
models = {
    "features": FEATURE_NAMES,
    "gbr": {"init": float(gbr.init_.constant_.ravel()[0]), "lr": gbr.learning_rate, "trees": trees},
    "baseline": ai_engine.baseline_vector[0].tolist(),
    "retention": {"coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])},
}
with open("static/models.js", "w") as f:
    f.write("window.DT_MODELS = " + json.dumps(models, separators=(",", ":")) + ";\n")
print("saved static/models.js")
