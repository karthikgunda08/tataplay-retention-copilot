import os
import sqlite3
import pandas as pd
import numpy as np

RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")

os.makedirs(CLEAN_DIR, exist_ok=True)


def audit_raw():
    print("=== TASK 2: AUDIT RAW TABLES ===")
    subs = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"))

    for name, df in [("subscribers.csv", subs), ("recharges.csv", rech)]:
        print(f"\n--- {name} ---")
        print(f"Shape: {df.shape}")
        summary = pd.DataFrame({
            "dtype": df.dtypes,
            "missing_count": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
        })
        print(summary)

    # Exact audit checkpoints for subscribers
    age_num = pd.to_numeric(subs["age"], errors="coerce")
    age_out = ((age_num < 10) | (age_num > 100)).sum()
    print("\nSubscribers Audit Checkpoints:")
    print(f"  Rows: {len(subs)}")
    print(f"  Exact duplicates: {subs.duplicated().sum()}")
    print(f"  Distinct subscriber_id: {subs['subscriber_id'].nunique()}")
    print(f"  Blank age: {subs['age'].isna().sum()}")
    print(f"  Age outside 10-100: {age_out}")
    print(f"  Blank payment_mode: {subs['payment_mode'].isna().sum()}")
    print(f"  Distinct raw city spellings: {subs['city'].nunique(dropna=True)}")
    print(f"  Distinct raw auto_renew spellings: {subs['auto_renew'].nunique(dropna=True)}")
    print(f"  Blank next_cycle_recharge_inr: {subs['next_cycle_recharge_inr'].isna().sum()}")

    # Exact audit checkpoints for recharges
    amt_num = pd.to_numeric(rech["amount_inr"], errors="coerce")
    non_num_amt = amt_num.isna().sum()
    orphan_subs = (~rech["subscriber_id"].isin(subs["subscriber_id"])).sum()
    print("\nRecharges Audit Checkpoints:")
    print(f"  Rows: {len(rech)}")
    print(f"  Exact duplicates: {rech.duplicated().sum()}")
    print(f"  Distinct recharge_id: {rech['recharge_id'].nunique()}")
    print(f"  Non-numeric amount_inr: {non_num_amt}")
    print(f"  Distinct raw status spellings: {rech['status'].nunique(dropna=True)}")
    print(f"  Orphan subscriber_id rows: {orphan_subs}")

    return subs, rech


def clean_data(subs_raw, rech_raw):
    print("\n=== TASK 3: CLEAN SUBSCRIBERS ===")
    subs = subs_raw.drop_duplicates().copy()

    # Standardise city
    city_map = {
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "bombay": "Mumbai",
        "mumbai": "Mumbai",
        "madras": "Chennai",
        "chennai": "Chennai",
        "calcutta": "Kolkata",
        "kolkata": "Kolkata",
        "new delhi": "Delhi",
        "delhi": "Delhi",
        "hyd": "Hyderabad",
        "hyderabad": "Hyderabad",
        "pune": "Pune",
    }
    subs["city"] = subs["city"].str.strip().str.lower().map(city_map)

    # Standardise auto_renew
    auto_map = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
    subs["auto_renew"] = subs["auto_renew"].str.strip().str.lower().map(auto_map)

    # Impossible ages -> NaN (do NOT impute in Part A)
    subs["age"] = pd.to_numeric(subs["age"], errors="coerce")
    bad_age_mask = (subs["age"] < 10) | (subs["age"] > 100)
    print(f"  Ages set to NaN (outside 10-100): {bad_age_mask.sum()}")
    subs.loc[bad_age_mask, "age"] = np.nan

    print(f"  Clean subscriber rows: {len(subs)}")
    print("  City counts:\n", subs["city"].value_counts().to_dict())
    print("  auto_renew counts:", subs["auto_renew"].value_counts().to_dict())
    print(f"  Remaining missing age: {subs['age'].isna().sum()}")
    print(f"  Remaining missing payment_mode: {subs['payment_mode'].isna().sum()}")
    churn_count = int(subs["churned"].sum())
    print(f"  Churned: {churn_count} ({churn_count / len(subs) * 100:.2f}%)")

    print("\n=== TASK 4: CLEAN RECHARGES ===")
    rech = rech_raw.drop_duplicates().copy()
    dups_removed = len(rech_raw) - len(rech)
    before_orphan = len(rech)
    rech = rech[rech["subscriber_id"].isin(subs["subscriber_id"])].copy()
    orphans_removed = before_orphan - len(rech)

    rech["status"] = rech["status"].str.strip().str.lower()

    amt_num = pd.to_numeric(rech["amount_inr"], errors="coerce")
    bad_amt_mask = amt_num.isna()
    rebuilt_count = int(bad_amt_mask.sum())

    monthly_lookup = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    rech["amount_inr"] = amt_num
    rech.loc[bad_amt_mask, "amount_inr"] = rech.loc[bad_amt_mask, "subscriber_id"].map(monthly_lookup)

    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.strftime("%Y-%m-%d")

    print(f"  Duplicates removed: {dups_removed}")
    print(f"  Orphan subscriber rows removed: {orphans_removed}")
    print(f"  Clean recharge rows: {len(rech)}")
    print(f"  Amounts rebuilt from monthly_recharge_inr: {rebuilt_count}")
    print("  Status counts:", rech["status"].value_counts().to_dict())
    total_succ = rech.loc[rech["status"] == "success", "amount_inr"].sum()
    print(f"  Total successful recharge amount: INR {total_succ:,.0f}")

    # Save clean CSVs
    plans = pd.read_csv(os.path.join(RAW_DIR, "plans.csv"))
    subs.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
    rech.to_csv(os.path.join(CLEAN_DIR, "recharges.csv"), index=False)
    plans.to_csv(os.path.join(CLEAN_DIR, "plans.csv"), index=False)
    print("\nSaved clean CSVs to data/clean/")

    return subs, rech, plans


def store_and_query(subs, rech, plans):
    print("\n=== TASK 5: STORE IN SQLITE & RUN QUERIES ===")
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    subs.to_sql("subscribers", conn, index=False, if_exists="replace")
    rech.to_sql("recharges", conn, index=False, if_exists="replace")
    plans.to_sql("plans", conn, index=False, if_exists="replace")

    with open(SQL_PATH, "r", encoding="utf-8") as f:
        raw_sql = f.read()

    # Split statements on semicolon
    queries = [q.strip() for q in raw_sql.split(";") if q.strip()]

    # Q1
    q1 = pd.read_sql_query(queries[0], conn)
    print("\n--- Q1: Revenue by Plan ---")
    print(q1.to_string(index=False))

    # Confirm one row (Premium) with pandas groupby
    merged = (
        rech[rech["status"] == "success"]
        .merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
        .merge(plans[["plan_id", "plan_name"]], on="plan_id")
    )
    pd_check = merged.groupby("plan_name").agg(
        total_revenue=("amount_inr", "sum"),
        avg_recharge=("amount_inr", "mean"),
        distinct_subs=("subscriber_id", "nunique"),
    ).loc["Premium"]
    print(f"Pandas confirm (Premium): sum={pd_check['total_revenue']:,.0f}, avg={pd_check['avg_recharge']:.2f}, subs={int(pd_check['distinct_subs'])}")

    # Q2
    q2 = pd.read_sql_query(queries[1], conn)
    print("\n--- Q2: Never Successfully Recharged ---")
    print(f"Total: {len(q2)}, tenure_months == 0: {(q2['tenure_months'] == 0).sum()}")

    # Q3
    q3 = pd.read_sql_query(queries[2], conn)
    print("\n--- Q3: Rank 1 Counts per City ---")
    rank1_counts = q3[q3["rnk"] == 1].groupby("city")["subscriber_id"].count()
    print(rank1_counts.to_dict())
    print("Kolkata first 4 rows:")
    print(q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

    # Q4
    q4 = pd.read_sql_query(queries[3], conn)
    print("\n--- Q4: Running Total for TP00010 ---")
    print(q4.to_string(index=False))

    conn.close()


if __name__ == "__main__":
    subs_raw, rech_raw = audit_raw()
    subs_clean, rech_clean, plans_df = clean_data(subs_raw, rech_raw)
    store_and_query(subs_clean, rech_clean, plans_df)