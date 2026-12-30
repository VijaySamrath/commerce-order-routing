"""Train a model that predicts P(late) for a shipment. Saves model.json."""
import json
from pathlib import Path

from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from routing.features import FEATURES, featurize
from routing.sim import make_history

OUT = Path(__file__).parent / "artifacts"
OUT.mkdir(exist_ok=True)

hist = make_history(20_000)
hist.to_csv(OUT / "history.csv", index=False)
X, y = featurize(hist), hist["late"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=1, stratify=y)

model = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                      subsample=0.9, colsample_bytree=0.9, eval_metric="logloss")
model.fit(X_tr, y_tr)
p = model.predict_proba(X_te)[:, 1]

metrics = {
    "rows": int(len(hist)),
    "late_rate": round(float(y.mean()), 3),
    "holdout_auc": round(float(roc_auc_score(y_te, p)), 3),
    "holdout_brier": round(float(brier_score_loss(y_te, p)), 3),
    "top_features": sorted(((f, round(float(v), 3)) for f, v in zip(FEATURES, model.feature_importances_)),
                           key=lambda t: -t[1])[:5],
}
model.save_model(OUT / "late_model.json")
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
