import os
import sys
import joblib
import numpy as np
import pandas as pd

# Allow importing features.py from the repository root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from features import NUMERIC_FEATURES, CATEGORICAL_FEATURES, ALL_FEATURES, build_features

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def make_preprocessor(num_cols, cat_cols):
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]), cat_cols),
        ]
    )


def eval_at_threshold(y_true, probs, threshold):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    cost = 1200 * int(fn) + 300 * int(fp)
    return {
        "threshold": round(float(threshold), 2),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
        "cost": cost,
    }


def main():
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv"))
    df = build_features(subs, rech)

    print("=== TASK 1 & 2: CLASS BALANCE, FEATURES & SPLIT ===")
    y = df["churned"]
    print(f"Class balance: {int(y.sum())} of {len(y)} ({y.mean() * 100:.2f}%)")
    print(f"Missing recency_days: {int(df['recency_days'].isna().sum())}")

    # 3-way stratified split: 20% test, then 25% of remaining (20% overall) val, 60% train
    df_temp, df_test = train_test_split(df, test_size=0.2, stratify=y, random_state=42)
    df_train, df_val = train_test_split(
        df_temp, test_size=0.25, stratify=df_temp["churned"], random_state=42
    )
    print(f"Split sizes: train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")
    print(
        f"Churners:    train={int(df_train['churned'].sum())}, "
        f"val={int(df_val['churned'].sum())}, test={int(df_test['churned'].sum())}"
    )

    X_train, y_train = df_train[ALL_FEATURES], df_train["churned"]
    X_val, y_val = df_val[ALL_FEATURES], df_val["churned"]
    X_test, y_test = df_test[ALL_FEATURES], df_test["churned"]

    # Task 2(c): Leakage experiment
    print("\n=== TASK 2(c): LEAKAGE EXPERIMENT ===")
    leak_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]
    leak_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    rf_leak = Pipeline([
        ("prep", make_preprocessor(leak_num, leak_cat)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    rf_leak.fit(df_train[leak_num + leak_cat], y_train)
    pred_leak = rf_leak.predict(df_val[leak_num + leak_cat])
    print(f"With leakage    -> Val Acc: {accuracy_score(y_val, pred_leak):.3f}, Val F1: {f1_score(y_val, pred_leak):.3f}")

    rf_clean = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    rf_clean.fit(X_train, y_train)
    pred_clean = rf_clean.predict(X_val)
    print(f"Without leakage -> Val Acc: {accuracy_score(y_val, pred_clean):.3f}, Val F1: {f1_score(y_val, pred_clean):.3f}")

    # Task 3: Preprocess without leakage
    print("\n=== TASK 3: PREPROCESSING CHECKS ===")
    prep = make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    X_train_t = prep.fit_transform(X_train)
    X_val_t = prep.transform(X_val)
    age_idx = NUMERIC_FEATURES.index("age")
    tenure_idx = NUMERIC_FEATURES.index("tenure_months")
    learned_median_age = prep.named_transformers_["num"].named_steps["imputer"].statistics_[age_idx]
    learned_mean_tenure = prep.named_transformers_["num"].named_steps["scaler"].mean_[tenure_idx]
    full_mean_tenure = df["tenure_months"].mean()

    print(f"Output columns: {X_train_t.shape[1]}")
    print(f"Learned median age (train): {learned_median_age:.1f}")
    print(f"Scaler mean tenure (train): {learned_mean_tenure:.2f} vs Full-data mean: {full_mean_tenure:.2f}")
    assert not np.isnan(X_train_t).any() and not np.isnan(X_val_t).any(), "NaNs remain after transform!"
    print("Confirmed: 0 missing values remain after transform.")

    # Task 4: Baseline, simple models, overfitting
    print("\n=== TASK 4: BASELINES & OVERFITTING ===")
    maj_pred = np.zeros_like(y_val)
    print(f"Majority baseline -> Val Acc: {accuracy_score(y_val, maj_pred):.3f}, Val F1: {f1_score(y_val, maj_pred):.3f}")

    lr_base = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    lr_base.fit(X_train, y_train)
    lr_pred = lr_base.predict(X_val)
    print(
        f"LogisticRegression -> Val Acc: {accuracy_score(y_val, lr_pred):.3f}, "
        f"Prec: {precision_score(y_val, lr_pred):.3f}, "
        f"Rec: {recall_score(y_val, lr_pred):.3f}, F1: {f1_score(y_val, lr_pred):.3f}"
    )

    dt_unres = Pipeline([
        ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
        ("clf", DecisionTreeClassifier(random_state=42)),
    ])
    dt_unres.fit(X_train, y_train)
    print(
        f"Unrestricted DT   -> Train Acc: {accuracy_score(y_train, dt_unres.predict(X_train)):.3f}, "
        f"Val F1: {f1_score(y_val, dt_unres.predict(X_val)):.3f}"
    )
    print(
        f"Default RF        -> Train Acc: {accuracy_score(y_train, rf_clean.predict(X_train)):.3f}, "
        f"Val F1: {f1_score(y_val, pred_clean):.3f}"
    )

    print("\nDecision Tree max_depth sweep (1..10):")
    for d in range(1, 11):
        dt = Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", DecisionTreeClassifier(max_depth=d, random_state=42)),
        ])
        dt.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, dt.predict(X_train))
        va_f1 = f1_score(y_val, dt.predict(X_val))
        print(f"  depth={d:2d} | train_acc={tr_acc:.3f} | val_f1={va_f1:.3f}")

    # Task 5: Tune with Cross-Validation
    print("\n=== TASK 5: GRID SEARCH CV (5-FOLD STRATIFIED) ===")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    lr_grid = GridSearchCV(
        Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    lr_grid.fit(X_train, y_train)
    lr_best_idx = lr_grid.best_index_
    print(
        f"LogReg -> best_params={lr_grid.best_params_}, "
        f"CV F1={lr_grid.best_score_:.3f} (std={lr_grid.cv_results_['std_test_score'][lr_best_idx]:.3f})"
    )

    rf_grid = GridSearchCV(
        Pipeline([
            ("prep", make_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clf", RandomForestClassifier(random_state=42)),
        ]),
        param_grid={
            "clf__n_estimators": [50, 100, 150],
            "clf__max_depth": [3, 4, 5, 6, 8],
            "clf__max_features": [3, 4, 5],
        },
        cv=cv,
        scoring="f1",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    rf_best_idx = rf_grid.best_index_
    n_combos = len(rf_grid.cv_results_["params"])
    print(f"RF     -> combos={n_combos}, fits={n_combos * 5}")
    print(
        f"RF     -> best_params={rf_grid.best_params_}, "
        f"CV F1={rf_grid.best_score_:.3f} (std={rf_grid.cv_results_['std_test_score'][rf_best_idx]:.3f})"
    )

    # Task 6: Threshold by cost on Validation, then evaluate ONCE on Test
    print("\n=== TASK 6: COST-OPTIMAL THRESHOLD (VAL) & FINAL TEST ===")
    thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)

    models = {"Random Forest": rf_grid.best_estimator_, "Logistic Regression": lr_grid.best_estimator_}
    best_val = {}
    for name, pipe in models.items():
        val_probs = pipe.predict_proba(X_val)[:, 1]
        results = [eval_at_threshold(y_val, val_probs, t) for t in thresholds]
        best = min(results, key=lambda r: r["cost"])
        best_val[name] = best
        print(f"VAL {name:20s} -> best_thr={best['threshold']:.2f}, val_cost=INR {best['cost']:,}")

    # Select model strictly by lowest validation cost
    selected_name = min(best_val, key=lambda k: best_val[k]["cost"])
    selected_pipe = models[selected_name]
    print(f"\nSelected model (by validation cost): {selected_name}")

    no_action_cost = 1200 * int(y_test.sum())
    offer_all_cost = 300 * int((y_test == 0).sum())
    print(f"Reference policies on TEST -> No action: INR {no_action_cost:,} | Offer everybody: INR {offer_all_cost:,}")

    for name, pipe in models.items():
        thr = best_val[name]["threshold"]
        test_probs = pipe.predict_proba(X_test)[:, 1]
        res = eval_at_threshold(y_test, test_probs, thr)
        print(
            f"TEST {name:19s} (thr={thr:.2f}) -> "
            f"TN={res['tn']} FP={res['fp']} FN={res['fn']} TP={res['tp']} | "
            f"Prec={res['precision']:.3f} Rec={res['recall']:.3f} F1={res['f1']:.3f} | "
            f"Cost=INR {res['cost']:,} ({res['cost'] / no_action_cost * 100:.1f}% of no-action)"
        )

    # Task 7: Explain, Persist and Score
    print("\n=== TASK 7: EXPLAIN, PERSIST & SCORE ===")
    rf_pipe = rf_grid.best_estimator_
    feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
    importances = rf_pipe.named_steps["clf"].feature_importances_
    top5_idx = np.argsort(importances)[::-1][:5]
    print("Top 5 Random Forest features:")
    for idx in top5_idx:
        print(f"  {feat_names[idx]:35s}: {importances[idx]:.4f}")

    lr_pipe = lr_grid.best_estimator_
    lr_names = lr_pipe.named_steps["prep"].get_feature_names_out()
    lr_coefs = lr_pipe.named_steps["clf"].coef_[0]
    coef_map = dict(zip(lr_names, lr_coefs))
    print("\nKey Logistic Regression coefficients:")
    for key in ["num__support_calls_90d", "num__tenure_months", "num__n_failed_6m", "cat__auto_renew_No"]:
        if key in coef_map:
            print(f"  {key:35s}: {coef_map[key]:+.4f}")

    # Save and reload selected model
    model_path = os.path.join(OUT_DIR, "churn_model.joblib")
    joblib.dump(selected_pipe, model_path)
    reloaded_pipe = joblib.load(model_path)

    orig_probs = selected_pipe.predict_proba(X_test)[:, 1]
    reloaded_probs = reloaded_pipe.predict_proba(X_test)[:, 1]
    assert np.array_equal(orig_probs, reloaded_probs), "Reloaded model predictions do not match!"
    print(f"\nSaved & reloaded {model_path}: exact prediction match confirmed.")

    # Write outputs/test_scores.csv
    scores_df = pd.DataFrame({
        "subscriber_id": df_test["subscriber_id"].values,
        "churn_probability": orig_probs,
        "churned": y_test.values,
    })
    scores_path = os.path.join(OUT_DIR, "test_scores.csv")
    scores_df.to_csv(scores_path, index=False)
    print(f"Saved {scores_path} ({len(scores_df)} rows).")


if __name__ == "__main__":
    main()
