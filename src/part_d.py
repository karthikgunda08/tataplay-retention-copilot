import glob
import json
import os
import re
import sys
from typing import Literal, Optional

import chromadb
from chromadb.utils import embedding_functions
import pandas as pd
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, ValidationError

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import mock_llm
import llm_client
from llm_client import call_llm

RAW_DIR = os.path.join("data", "raw")
POL_DIR = os.path.join("data", "policies")
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def lc_to_api_messages(prompt_value):
    """Convert LangChain PromptValue messages to OpenRouter-style role/content dicts."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    return [
        {"role": role_map.get(m.type, "user"), "content": m.content}
        for m in prompt_value.to_messages()
    ]


# ==============================================================================
# TASK 1: CLIENT DEMONSTRATIONS
# ==============================================================================
def run_task_1_demos():
    print("=== TASK 1: LLM CLIENT DEMONSTRATIONS ===")

    # (a) 401 and 404
    mock_llm.reset()
    r401 = mock_llm.post(mock_llm.URL, headers={"Content-Type": "application/json"}, json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})
    r404 = mock_llm.post("https://openrouter.ai/api/v1/wrong", headers={"Authorization": "Bearer k"}, json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})
    print(f"(a) Missing Auth status: {r401.status_code} | Wrong URL status: {r404.status_code}")

    # (b) max_tokens=3 -> finish_reason="length"
    mock_llm.reset()
    llm_client.reset_stats()
    txt = call_llm([{"role": "user", "content": "Hello"}], max_tokens=3)
    print(f"(b) max_tokens=3 -> finish_reason={llm_client.STATS['last_finish_reason']!r}, text={txt!r}")

    # (c) Stateless memory test
    mock_llm.reset()
    ans1 = call_llm([{"role": "user", "content": "What is my name?"}])
    ans2 = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"},
    ])
    print(f"(c) Alone: {ans1!r} | With history: {ans2!r}")

    # (d) 30 simple calls -> 3 rate limits recovered, 33 total post() calls
    mock_llm.reset()
    llm_client.reset_stats()
    for _ in range(30):
        call_llm([{"role": "user", "content": "ping"}])
    print(
        f"(d) 30 calls -> rate_limits_recovered={llm_client.STATS['rate_limits_recovered']}, "
        f"total_post_calls={mock_llm._state['calls']}"
    )


# ==============================================================================
# TASK 2: PROMPT DESIGN & FEW-SHOT CLASSIFICATION
# ==============================================================================
def run_task_2_classifier():
    print("\n=== TASK 2: PROMPT DESIGN & FEW-SHOT CLASSIFICATION ===")
    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    readable = tickets[tickets["text"].str.strip() != "..."].copy().reset_index(drop=True)
    examples_df = pd.read_csv(os.path.join(RAW_DIR, "few_shot_examples.csv"))
    valid_labels = {"billing", "signal", "plan_change", "cancellation"}

    weak_sys = "TICKET CLASSIFIER. Classify the ticket."
    strong_sys = (
        "TICKET CLASSIFIER. You are a Tata Play customer support triage assistant. "
        "Classify each support ticket into exactly one of these four labels: "
        "billing, signal, plan_change, cancellation. "
        "Respond with only the label and nothing else. Do not invent or create new labels."
    )
    few_shot_block = "\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}" for _, row in examples_df.iterrows()
    )
    few_shot_sys = strong_sys + "\n\nExamples:\n" + few_shot_block

    def invoke_llm(prompt_value):
        return call_llm(lc_to_api_messages(prompt_value), temperature=0.0, max_tokens=50)

    results = {}
    for name, sys_prompt in [("weak", weak_sys), ("zero_shot", strong_sys), ("few_shot", few_shot_sys)]:
        mock_llm.reset()
        llm_client.reset_stats()
        prompt = ChatPromptTemplate.from_messages([("system", "{sys_prompt}"), ("human", "{ticket}")])
        chain = prompt | invoke_llm | StrOutputParser()
        preds = [chain.invoke({"sys_prompt": sys_prompt, "ticket": t}).strip() for t in readable["text"]]
        results[name] = preds

        n_valid = sum(p in valid_labels for p in preds)
        n_correct = sum(p == true for p, true in zip(preds, readable["true_category"]))
        acc = n_correct / len(readable) * 100
        print(
            f"  {name:10s} -> valid={n_valid}/{len(readable)}, "
            f"correct={n_correct}/{len(readable)} ({acc:.2f}%), "
            f"rate_limits_recovered={llm_client.STATS['rate_limits_recovered']}"
        )

    out_df = pd.DataFrame({
        "ticket_id": readable["ticket_id"],
        "true_category": readable["true_category"],
        "zero_shot": results["zero_shot"],
        "few_shot": results["few_shot"],
    })
    out_df.to_csv(os.path.join(OUT_DIR, "ticket_classification.csv"), index=False)

    wrong = readable[out_df["few_shot"] != out_df["true_category"]].copy()
    wrong["predicted"] = out_df.loc[wrong.index, "few_shot"]
    print("\nFew-shot misclassified tickets:")
    for _, r in wrong.iterrows():
        print(f"  {r['ticket_id']} | true={r['true_category']} | pred={r['predicted']} | text={r['text']}")


# ==============================================================================
# TASK 3: VALIDATED STRUCTURED EXTRACTION
# ==============================================================================
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def run_task_3_extraction():
    print("\n=== TASK 3: VALIDATED STRUCTURED EXTRACTION ===")

    # Hand-made Pydantic demonstrations
    r1 = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=True)
    print(f"Demo 1 (urgency='3'): parsed urgency={r1.urgency} (type={type(r1.urgency).__name__})")

    for label, kwargs in [
        ("Demo 2 (urgency=9)", {"category": "billing", "urgency": 9, "wants_refund": False}),
        ("Demo 3 (category='refund')", {"category": "refund", "urgency": 3, "wants_refund": True}),
    ]:
        try:
            TicketRecord(**kwargs)
        except ValidationError as e:
            err = e.errors()[0]
            print(f"{label}: field={err['loc']}, error_type={err['type']}")

    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR. Extract the ticket fields as JSON.\n{format_instructions}"),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    tickets = pd.read_csv(os.path.join(RAW_DIR, "tickets.csv"))
    mock_llm.reset()
    llm_client.reset_stats()

    valid_first = 0
    valid_retry = 0
    manual_review = 0
    first_fail_json = 0
    first_fail_schema = 0
    wants_refund_true = 0
    null_sid = 0
    out_path = os.path.join(OUT_DIR, "ticket_extractions.jsonl")

    with open(out_path, "w", encoding="utf-8") as f:
        for _, row in tickets.iterrows():
            tid = row["ticket_id"]
            text = str(row["text"])
            messages = lc_to_api_messages(prompt.invoke({"ticket_text": text}))

            record_json = None
            status = "manual_review"
            attempts = 0

            for attempt in range(1, 4):  # 1 initial + up to 2 retries
                attempts = attempt
                reply = call_llm(messages, temperature=0.0, max_tokens=300)
                try:
                    parsed = parser.parse(reply)
                    record_json = json.loads(parsed.model_dump_json())
                    status = "valid"
                    if attempt == 1:
                        valid_first += 1
                    else:
                        valid_retry += 1
                    if parsed.wants_refund:
                        wants_refund_true += 1
                    if parsed.subscriber_id is None:
                        null_sid += 1
                    break
                except OutputParserException as exc:
                    if attempt == 1:
                        # Distinguish invalid JSON vs valid JSON failing schema
                        try:
                            json.loads(reply)
                            first_fail_schema += 1
                        except json.JSONDecodeError:
                            first_fail_json += 1
                    messages.append({"role": "assistant", "content": reply})
                    messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

            if status == "manual_review":
                manual_review += 1

            line = {
                "ticket_id": tid,
                "status": status,
                "attempts": attempts,
                "record": record_json,
            }
            f.write(json.dumps(line) + "\n")

    print(f"\nExtraction Summary (150 tickets):")
    print(f"  Valid on 1st attempt: {valid_first}")
    print(f"  Valid after retry:    {valid_retry}")
    print(f"  Manual review:        {manual_review}")
    print(f"  1st-attempt failures: {first_fail_json + first_fail_schema} (invalid JSON={first_fail_json}, schema={first_fail_schema})")
    print(f"  Rate limits recovered:{llm_client.STATS['rate_limits_recovered']}")
    print(f"  Among valid records:  wants_refund=True: {wants_refund_true}, subscriber_id=null: {null_sid}")


# ==============================================================================
# TASK 4: RETRIEVAL-AUGMENTED POLICY ASSISTANT
# ==============================================================================
def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping character chunks without redundant tail chunks."""
    chunks = []
    step = size - overlap
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def build_policy_collection(client, name, ef, size=400, overlap=60):
    """Chunk all policy files and index them in a cosine-similarity ChromaDB collection."""
    col = client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=ef,
    )
    ids, docs, metas = [], [], []
    per_file = {}
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        chunks = chunk_text(text, size=size, overlap=overlap)
        per_file[fname] = len(chunks)
        for idx, ch in enumerate(chunks):
            ids.append(f"{fname}__chunk_{idx}")
            docs.append(ch)
            metas.append({"source": fname, "chunk": idx})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col, per_file


def retrieve(col, query, k=3):
    """Retrieve top-k chunks with cosine similarity (1 - distance)."""
    res = col.query(query_texts=[query], n_results=k)
    out = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        out.append({
            "source": meta["source"],
            "similarity": float(1.0 - dist),
            "text": doc,
        })
    return out


def run_task_4_rag():
    print("\n=== TASK 4: RETRIEVAL-AUGMENTED POLICY ASSISTANT ===")
    client = chromadb.Client()
    ef = embedding_functions.ONNXMiniLM_L6_V2()

    col_400, counts_400 = build_policy_collection(client, "policies_400", ef, size=400, overlap=60)
    print(f"(a) Chunk counts (400/60): total={sum(counts_400.values())} | {counts_400}")

    eval_df = pd.read_csv(os.path.join(RAW_DIR, "policy_eval.csv")).fillna("")

    # Keyword baseline
    pol_words = {}
    for path in sorted(glob.glob(os.path.join(POL_DIR, "*.txt"))):
        fname = os.path.basename(path)
        with open(path, "r", encoding="utf-8") as f:
            pol_words[fname] = set(re.findall(r"[a-z]+", f.read().lower())) - mock_llm.STOP

    ans_sims, unans_sims = [], []
    top3_hits, top1_hits, kw_hits = 0, 0, 0
    retrieved_cache = []

    for _, row in eval_df.iterrows():
        q = row["question"]
        exp_file = row["expected_file"]
        hits = retrieve(col_400, q, k=3)
        retrieved_cache.append(hits)

        top1_src = hits[0]["source"]
        top1_sim = hits[0]["similarity"]
        hit3 = exp_file != "" and any(h["source"] == exp_file for h in hits)

        if exp_file != "":
            ans_sims.append(top1_sim)
            if hit3:
                top3_hits += 1
            if top1_src == exp_file:
                top1_hits += 1
            q_words = set(re.findall(r"[a-z]+", q.lower())) - mock_llm.STOP
            kw_best = max(sorted(pol_words.keys()), key=lambda fn: len(q_words & pol_words[fn]))
            if kw_best == exp_file:
                kw_hits += 1
        else:
            unans_sims.append(top1_sim)

    threshold = round((min(ans_sims) + max(unans_sims)) / 2, 3)
    margin = min(ans_sims) - max(unans_sims)
    print(f"(c) Answerable top-3 hits: {top3_hits}/12 | top-1 hits: {top1_hits}/12 | Keyword baseline: {kw_hits}/12")
    print(f"    Answerable top-1 sim:   {min(ans_sims):.3f} to {max(ans_sims):.3f} (mean {sum(ans_sims)/len(ans_sims):.3f})")
    print(f"    Unanswerable top-1 sim: {[round(s, 3) for s in unans_sims]}")
    print(f"(d) Chosen threshold: {threshold:.3f} (margin={margin:.3f})")

    def answer_grounded(question, hits, thr):
        if hits[0]["similarity"] < thr:
            return "I don't have enough information to answer that.", []
        ctx = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
        msgs = [
            {
                "role": "system",
                "content": "POLICY ASSISTANT. Answer the question using only the context below. If the context does not contain the answer, say I don't have enough information to answer that.",
            },
            {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nQUESTION:\n{question}"},
        ]
        return call_llm(msgs, temperature=0.0, max_tokens=300), [h["source"] for h in hits]

    def answer_ungrounded(question):
        msgs = [
            {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
            {"role": "user", "content": question},
        ]
        return call_llm(msgs, temperature=0.0, max_tokens=300)

    mock_llm.reset()
    rows_out = []
    grounded_fact_hits = 0
    unans_fallback_hits = 0
    for idx, row in eval_df.iterrows():
        q, exp_file, exp_fact = row["question"], row["expected_file"], row["expected_fact"]
        hits = retrieved_cache[idx]
        g_ans, _ = answer_grounded(q, hits, threshold)
        u_ans = answer_ungrounded(q)

        if exp_file != "":
            if exp_fact.lower() in g_ans.lower():
                grounded_fact_hits += 1
        else:
            if g_ans == "I don't have enough information to answer that.":
                unans_fallback_hits += 1

        rows_out.append({
            "question": q,
            "expected_file": exp_file,
            "top1_source": hits[0]["source"],
            "top1_similarity": round(hits[0]["similarity"], 4),
            "hit_at_3": exp_file != "" and any(h["source"] == exp_file for h in hits),
            "grounded_answer": g_ans,
            "ungrounded_answer": u_ans,
        })

    pd.DataFrame(rows_out).to_csv(os.path.join(OUT_DIR, "rag_eval.csv"), index=False)
    print(f"    Grounded fact hits: {grounded_fact_hits}/12 | Unanswerable fallbacks: {unans_fallback_hits}/4")

    # (e) Chunk size comparison: 200 / 30
    col_200, counts_200 = build_policy_collection(client, "policies_200", ef, size=200, overlap=30)
    mock_llm.reset()
    in_top3_200 = 0
    ans_ok_200 = 0
    for _, row in eval_df[eval_df["expected_file"] != ""].iterrows():
        q, exp_fact = row["question"], row["expected_fact"]
        hits = retrieve(col_200, q, k=3)
        if any(exp_fact.lower() in h["text"].lower() for h in hits):
            in_top3_200 += 1
        g_ans, _ = answer_grounded(q, hits, threshold)
        if exp_fact.lower() in g_ans.lower():
            ans_ok_200 += 1
    print(f"(e) Chunk 200/30 -> total_chunks={sum(counts_200.values())}, fact_in_top3={in_top3_200}/12, grounded_correct={ans_ok_200}/12")


if __name__ == "__main__":
    run_task_1_demos()
    run_task_2_classifier()
    run_task_3_extraction()
    run_task_4_rag()
