import pandas as pd
import numpy as np
import json
import os

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Load data (same safe method)
base_dir = os.path.dirname(os.path.dirname(__file__))
file_path = os.path.join(base_dir, "data", "training_data.csv")

df = pd.read_csv(file_path)

X = df.drop("voter_turnout_pct", axis=1)
y = df["voter_turnout_pct"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Parameter grid
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5]
}

# Model
model = RandomForestRegressor(random_state=42)

# Random Search
search = RandomizedSearchCV(
    model,
    param_distributions=param_grid,
    n_iter=5,
    cv=3,
    scoring="neg_mean_absolute_error",
    random_state=42
)

search.fit(X_train, y_train)

best_model = search.best_estimator_
preds = best_model.predict(X_test)

mae = mean_absolute_error(y_test, preds)

# Save results
output = {
    "search_type": "random",
    "n_folds": 3,
    "total_trials": 5,
    "best_params": search.best_params_,
    "best_mae": mae,
    "best_cv_mae": -search.best_score_,
    "parent_run_name": "tuning-ballotcast"
}

os.makedirs(os.path.join(base_dir, "results"), exist_ok=True)

with open(os.path.join(base_dir, "results", "step2_s2.json"), "w") as f:
    json.dump(output, f, indent=4)

print("TUNING DONE")