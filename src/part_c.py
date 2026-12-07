import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, r2_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso

CLEAN_DIR = os.path.join("data", "clean")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    subs = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))
    test_scores = pd.read_csv(os.path.join(OUT_DIR, "test_scores.csv"))

    # =========================================================
    # TASK 1: K-MEANS CLUSTERING (K = 2..8)
    # =========================================================
    print("=== TASK 1: K-MEANS CLUSTERING (K=2..8) ===")
    cluster_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
    scaler_km = StandardScaler()
    X_km = scaler_km.fit_transform(subs[cluster_cols])

    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_km)
        sil = silhouette_score(X_km, labels)
        print(f"  K={k} | inertia={km.inertia_:8.1f} | silhouette={sil:.3f}")

    # =========================================================
    # TASK 2: PROFILE, NAME & ASSIGN (CHOSEN K = 4)
    # =========================================================
    print("\n=== TASK 2: SEGMENT PROFILES (K=4) ===")
    chosen_k = 4
    km_final = KMeans(n_clusters=chosen_k, n_init=10, random_state=42)
    subs["segment_id"] = km_final.fit_predict(X_km)

    profile = subs.groupby("segment_id").agg(
        size=("subscriber_id", "count"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("hours_watched_per_week", "mean"),
        mean_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )

    # Identify Premium (highest mean monthly recharge) and At-Risk (highest churn rate)
    premium_id = profile["mean_recharge"].idxmax()
    at_risk_id = profile["churn_rate"].idxmax()

    remaining = [i for i in profile.index if i not in (premium_id, at_risk_id)]
    # Name remaining two by mean_recharge (higher = Core Family, lower = Budget Casual)
    remaining_sorted = sorted(remaining, key=lambda i: profile.loc[i, "mean_recharge"], reverse=True)

    name_map = {
        premium_id: "Premium",
        at_risk_id: "At-Risk",
        remaining_sorted[0]: "Core Family",
        remaining_sorted[1]: "Budget Casual",
    }
    subs["segment_name"] = subs["segment_id"].map(name_map)
    profile["segment_name"] = profile.index.map(name_map)
    print(profile[["segment_name", "size", "mean_tenure", "mean_hours", "mean_recharge", "churn_rate"]].round(3))

    # Hand assignment of new subscriber: tenure=4, hours=15, monthly_recharge=520
    new_sub = pd.DataFrame([[4, 15.0, 520.0]], columns=cluster_cols)
    new_sub_scaled = scaler_km.transform(new_sub)[0]
    centroids = km_final.cluster_centers_
    dists = {i: float(np.linalg.norm(new_sub_scaled - centroids[i])) for i in range(chosen_k)}
    hand_seg = min(dists, key=dists.get)
    pred_seg = int(km_final.predict(scaler_km.transform(new_sub))[0])

    print("\nNew subscriber hand assignment (tenure=4, hours=15, recharge=520):")
    for seg_id, d in sorted(dists.items(), key=lambda x: x[1]):
        print(f"  Segment {seg_id} ({name_map[seg_id]:13s}): Euclidean distance = {d:.4f}")
    print(f"Hand nearest: {hand_seg} ({name_map[hand_seg]}) | kmeans.predict: {pred_seg} ({name_map[pred_seg]})")
    assert hand_seg == pred_seg, "Hand assignment does not match kmeans.predict!"

    # Save outputs/segments.csv
    seg_out = subs[["subscriber_id", "segment_id", "segment_name"]]
    seg_out.to_csv(os.path.join(OUT_DIR, "segments.csv"), index=False)
    print(f"Saved outputs/segments.csv ({len(seg_out)} rows).")

    # =========================================================
    # TASK 3: COLLINEARITY, RIDGE & LASSO SPEND MODEL
    # =========================================================
    print("\n=== TASK 3(a): COLLINEARITY ===")
    view_cols = [
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
    ]
    corr = subs[view_cols].corr()
    print(corr.round(3))
    print("\nPairs with |correlation| > 0.9:")
    for i in range(len(view_cols)):
        for j in range(i + 1, len(view_cols)):
            val = corr.iloc[i, j]
            if abs(val) > 0.9:
                print(f"  {view_cols[i]} -- {view_cols[j]}: {val:.3f}")

    print("\n=== TASK 3(b) & 3(c): SPEND MODELS (CHURNED = 0) ===")
    reg_features = [
        "monthly_recharge_inr",
        "tenure_months",
        "hours_watched_per_week",
        "hd_hours_per_week",
        "sports_hours_per_week",
        "channels_watched",
        "support_calls_90d",
    ]
    active = subs[subs["churned"] == 0].copy()
    X_reg = active[reg_features]
    y_reg = active["next_cycle_recharge_inr"]

    X_tr, X_te, y_tr, y_te = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
    print(f"Active subscribers split: train={len(X_tr)}, test={len(X_te)}")

    alphas = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

    # LinearRegression
    lr_pipe = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())])
    lr_pipe.fit(X_tr, y_tr)
    lr_pred = lr_pipe.predict(X_te)
    print(
        f"LinearRegression -> Test R2={r2_score(y_te, lr_pred):.4f}, "
        f"MAE={mean_absolute_error(y_te, lr_pred):.2f}, RMSE={root_mean_squared_error(y_te, lr_pred):.2f}"
    )

    # Ridge
    ridge_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Ridge())]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    ridge_grid.fit(X_tr, y_tr)
    ridge_best = ridge_grid.best_estimator_
    ridge_pred = ridge_best.predict(X_te)
    print(
        f"Ridge            -> best_alpha={ridge_grid.best_params_['reg__alpha']}, "
        f"CV R2={ridge_grid.best_score_:.4f}, Test R2={r2_score(y_te, ridge_pred):.4f}, "
        f"MAE={mean_absolute_error(y_te, ridge_pred):.2f}, RMSE={root_mean_squared_error(y_te, ridge_pred):.2f}"
    )

    # Lasso
    lasso_grid = GridSearchCV(
        Pipeline([("scaler", StandardScaler()), ("reg", Lasso(max_iter=10000))]),
        param_grid={"reg__alpha": alphas},
        cv=5,
        scoring="r2",
    )
    lasso_grid.fit(X_tr, y_tr)
    lasso_best = lasso_grid.best_estimator_
    lasso_pred = lasso_best.predict(X_te)
    print(
        f"Lasso            -> best_alpha={lasso_grid.best_params_['reg__alpha']}, "
        f"CV R2={lasso_grid.best_score_:.4f}, Test R2={r2_score(y_te, lasso_pred):.4f}, "
        f"MAE={mean_absolute_error(y_te, lasso_pred):.2f}, RMSE={root_mean_squared_error(y_te, lasso_pred):.2f}"
    )

    lasso_coefs = dict(zip(reg_features, lasso_best.named_steps["reg"].coef_))
    zero_feats = [f for f, c in lasso_coefs.items() if c == 0.0]
    print("Lasso exact-zero coefficients:", zero_feats)

    print("\n=== TASK 3(d): STABILITY EXPERIMENT ===")
    hours_idx = reg_features.index("hours_watched_per_week")
    lr_hours_coefs, ridge_hours_coefs = [], []
    for k in range(5):
        sub_X = X_tr.sample(frac=0.8, random_state=k)
        sub_y = y_tr.loc[sub_X.index]

        p_lr = Pipeline([("scaler", StandardScaler()), ("reg", LinearRegression())]).fit(sub_X, sub_y)
        p_rg = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=30))]).fit(sub_X, sub_y)

        lr_hours_coefs.append(p_lr.named_steps["reg"].coef_[hours_idx])
        ridge_hours_coefs.append(p_rg.named_steps["reg"].coef_[hours_idx])

    print(f"LinearRegression hours_watched coef pop std (ddof=0): {np.std(lr_hours_coefs, ddof=0):.4f}")
    print(f"Ridge(alpha=30)  hours_watched coef pop std (ddof=0): {np.std(ridge_hours_coefs, ddof=0):.4f}")

    # =========================================================
    # TASK 4: REVENUE AT RISK (TOP 15 TEST SUBSCRIBERS)
    # =========================================================
    print("\n=== TASK 4: REVENUE AT RISK (TOP 15) ===")
    test_full = test_scores.merge(subs.drop(columns=["churned"]), on="subscriber_id", how="left")
    test_full["predicted_next_recharge_inr"] = ridge_best.predict(test_full[reg_features]).round(2)
    test_full["revenue_at_risk_inr"] = (
        test_full["churn_probability"] * test_full["predicted_next_recharge_inr"]
    ).round(2)

    top15 = test_full.sort_values("revenue_at_risk_inr", ascending=False).head(15)
    priority_cols = [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned",
    ]
    top15_out = top15[priority_cols].copy()
    top15_out.to_csv(os.path.join(OUT_DIR, "retention_priority.csv"), index=False)

    print(top15_out.to_string(index=False))
    print(f"\nTop 15 sum of revenue_at_risk_inr: INR {top15_out['revenue_at_risk_inr'].sum():,.2f}")
    print(f"Top 15 actually churned: {int(top15_out['churned'].sum())} of 15")


if __name__ == "__main__":
    main()