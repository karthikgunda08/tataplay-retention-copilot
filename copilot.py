"""copilot.py -- End-to-end Retention Brief Copilot combining Parts A, B, C, and D."""

import glob
import json
import os
import sqlite3
from typing import Literal

import chromadb
from chromadb.utils import embedding_functions
import joblib
import numpy as np
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

import mock_llm
import llm_client
from llm_client import call_llm
from features import ALL_FEATURES, build_features

DB_PATH = os.path.join("data", "tataplay.db")
POL_DIR = os.path.join("data", "policies")
OUT_DIR = "outputs"
PRIORITY_PATH = os.path.join(OUT_DIR, "retention_priority.csv")
SEGMENTS_PATH = os.path.join(OUT_DIR, "segments.csv")
MODEL_PATH = os.path.join(OUT_DIR, "churn_model.joblib")
BRIEFS_OUT_PATH = os.path.join(OUT_DIR, "retention_briefs.jsonl")


class RetentionBrief(BaseModel):
    """Validated retention brief returned by the LLM."""
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def _chunk_text(text: str, size: int = 400, overlap: int = 60):
    """Split text into overlapping character chunks."""
    chunks = []
    step = size - overlap
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def _init_policy_collection():
    """Load the 5 policy files into an in-memory cosine-similarity ChromaDB collection."""
    client = chromadb.Client()
    ef = embedding_functions.ONNXMiniLM_L6_V2()
    col = client.create_collection(
        name="copilot_policies",
        metadata={"hnsw:space": "cosine"},
        embedding_function=ef,
    )
    ids, docs, metas = [], [], []
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        for idx, ch in enumerate(_chunk_text(text, size=400, overlap=60)):
            ids.append(f"{fname}__chunk_{idx}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": idx})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def _derive_risk_band(prob: float) -> str:
    """Map churn probability to High / Medium / Low risk band."""
    if prob >= 0.40:
        return "High"
    if prob >= 0.20:
        return "Medium"
    return "Low"


def _expected_recommended_action(risk_band: str, tenure_months: int, n_failed: int) -> str:
    if risk_band == "High":
        if n_failed >= 3:
            return "Offer an auto-renew setup call and a 7 day grace extension."
        if tenure_months >= 12:
            return "Offer a loyalty discount of 15 percent on the next three recharges."
        return "Offer a free add-on pack for 2 months."
    return "No retention offer applies; keep monitoring the account."


def _validate_brief(
    brief_obj: RetentionBrief,
    subscriber_id: str,
    risk_band: str,
    expected_action: str,
    retrieved_sources: set[str],
) -> None:
    if brief_obj.subscriber_id != subscriber_id:
        raise ValueError("Returned subscriber_id mismatch.")
    if brief_obj.risk_band != risk_band:
        raise ValueError("Returned risk_band mismatch.")
    if brief_obj.recommended_action != expected_action:
        raise ValueError("Returned recommended_action does not match the retention rule.")
    if brief_obj.policy_source not in retrieved_sources:
        raise ValueError("Returned policy_source was not among the retrieved policy chunks.")


# Lazy-loaded shared resources so build_brief(subscriber_id) can be called standalone
_RESOURCES = {}


def _get_resources():
    if not _RESOURCES:
        col = _init_policy_collection()
        _RESOURCES["col"] = col
        _RESOURCES["model"] = joblib.load(MODEL_PATH)
        _RESOURCES["priority_df"] = pd.read_csv(PRIORITY_PATH).set_index("subscriber_id")
        _RESOURCES["segments_df"] = pd.read_csv(SEGMENTS_PATH).set_index("subscriber_id")
    return _RESOURCES


def build_brief(subscriber_id: str) -> dict:
    """Build, validate, and return a grounded retention brief for one subscriber."""
    res = _get_resources()
    col = res["col"]
    model = res["model"]
    priority_df = res["priority_df"]
    segments_df = res["segments_df"]

    # (i) Query SQLite for tenure_months, n_failed_6m, and full subscriber/recharge rows
    conn = sqlite3.connect(DB_PATH)
    sql_facts = """
        SELECT
            s.tenure_months,
            COALESCE(SUM(CASE WHEN r.status = 'failed' THEN 1 ELSE 0 END), 0) AS n_failed_6m
        FROM subscribers s
        LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id
        WHERE s.subscriber_id = ?
        GROUP BY s.subscriber_id, s.tenure_months
    """
    fact_row = pd.read_sql_query(sql_facts, conn, params=(subscriber_id,)).iloc[0]
    tenure_months = int(fact_row["tenure_months"])
    n_failed = int(fact_row["n_failed_6m"])

    sub_df = pd.read_sql_query(
        "SELECT * FROM subscribers WHERE subscriber_id = ?", conn, params=(subscriber_id,)
    )
    rech_df = pd.read_sql_query(
        "SELECT * FROM recharges WHERE subscriber_id = ?", conn, params=(subscriber_id,)
    )
    conn.close()

    # Rebuild full feature row and convert SQLite None -> np.nan before scoring
    feat_df = build_features(sub_df, rech_df).replace({None: np.nan})

    # (ii) Compare stored churn_probability with live re-scoring from saved model
    stored_prob = float(priority_df.loc[subscriber_id, "churn_probability"])
    rescored_prob = float(model.predict_proba(feat_df[ALL_FEATURES])[:, 1][0])
    assert abs(stored_prob - rescored_prob) < 1e-4, (
        f"Probability mismatch for {subscriber_id}: stored={stored_prob:.6f}, rescored={rescored_prob:.6f}"
    )
    risk_band = _derive_risk_band(stored_prob)
    expected_action = _expected_recommended_action(risk_band, tenure_months, n_failed)

    # (iii) Read segment name
    segment_name = str(segments_df.loc[subscriber_id, "segment_name"])

    # (iv) Retrieve top 3 policy chunks
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed} failed recharges"
    )
    q_res = col.query(query_texts=[query], n_results=3)
    retrieved_sources = {meta["source"] for meta in q_res["metadatas"][0]}
    chunks_formatted = "\n\n".join(
        f"[{meta['source']}]\n{doc}"
        for doc, meta in zip(q_res["documents"][0], q_res["metadatas"][0])
    )

    # (v) Call LLM with exact RETENTION BRIEF prompt structure
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    system_msg = (
        "RETENTION BRIEF. Reply with one JSON object only, using only the policy context below.\n"
        + parser.get_format_instructions()
    )
    user_msg = (
        f"FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment_name}\n\n"
        f"POLICY CONTEXT:\n"
        f"{chunks_formatted}"
    )
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    # (vi) Parse, retry up to 2 times, and run consistency checks
    brief_obj = None
    for attempt in range(1, 4):
        reply = call_llm(messages, temperature=0.0, max_tokens=300)
        try:
            parsed = parser.parse(reply)
            _validate_brief(
                parsed,
                subscriber_id,
                risk_band,
                expected_action,
                retrieved_sources,
            )
            brief_obj = parsed
            break
        except (OutputParserException, ValueError) as exc:
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    if brief_obj is None:
        raise RuntimeError(f"Failed to validate RetentionBrief for {subscriber_id} after retries.")

    return {
        "facts": {
            "subscriber_id": subscriber_id,
            "churn_probability": round(stored_prob, 6),
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": n_failed,
            "segment": segment_name,
        },
        "brief": json.loads(brief_obj.model_dump_json()),
    }


def main():
    mock_llm.reset()
    llm_client.reset_stats()

    priority_df = pd.read_csv(PRIORITY_PATH)
    results = []
    with open(BRIEFS_OUT_PATH, "w", encoding="utf-8") as f:
        for sid in priority_df["subscriber_id"]:
            item = build_brief(sid)
            results.append(item)
            f.write(json.dumps(item) + "\n")

    print(f"=== TASK 5: RETENTION BRIEFS ({len(results)}/15 VALID & CONSISTENT) ===")
    bands = pd.Series([r["brief"]["risk_band"] for r in results]).value_counts().to_dict()
    actions = pd.Series([r["brief"]["recommended_action"] for r in results]).value_counts().to_dict()
    sources = pd.Series([r["brief"]["policy_source"] for r in results]).value_counts().to_dict()

    print("Counts by risk_band:", bands)
    print("Counts by recommended_action:")
    for act, cnt in actions.items():
        print(f"  {cnt:2d}x | {act}")
    print("Counts by policy_source:", sources)
    print(f"Saved {BRIEFS_OUT_PATH}.")


if __name__ == "__main__":
    main()