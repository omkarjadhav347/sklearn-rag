#!/usr/bin/env python3
"""Streamlit web UI for sklearn-rag.

Run locally:
    pip install streamlit
    set GEMINI_API_KEY=your-key-here
    streamlit run streamlit_app.py

Opens in your browser: type a question, see retrieved chunks with
citations, the cited answer, and the citation check. Retrieval-only
mode works without an API key. The scikit-learn clone must sit next
to this file (folder named scikit-learn), same as the CLI demo.
"""

import os
from pathlib import Path

import streamlit as st

from src.chunker import chunk_tree
from src.embedding_retriever import EmbeddingRetriever
from src.generator import generate_answer, validate_citations
from src.inheritance import build_alias_map
from src.method_boost import apply_method_boost
from src.reranker import CrossEncoderReranker

EVAL_MODULES = ["ensemble", "linear_model", "preprocessing", "model_selection"]
EXAMPLES = [
    "Where is RandomForestClassifier's fitting implemented?",
    "How does train_test_split shuffle the data?",
    "Where is GridSearchCV's fit loop implemented?",
    "How does StandardScaler compute mean and variance?",
]


@st.cache_resource(show_spinner="Indexing 1,111 chunks (first run only)…")
def load_pipeline():
    repo = Path(__file__).resolve().parent / "scikit-learn"
    if not (repo / "sklearn").exists():
        # Streamlit Cloud: no local clone. Sparse-clone only the four
        # eval modules at the pinned commit.
        import subprocess
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none",
             "--sparse", "https://github.com/scikit-learn/scikit-learn.git",
             str(repo)], check=True)
        subprocess.run(
            ["git", "-C", str(repo), "sparse-checkout", "set"] +
            [f"sklearn/{m}" for m in EVAL_MODULES], check=True)
    chunks = []
    for module in EVAL_MODULES:
        module_chunks = chunk_tree(repo / "sklearn" / module)
        for c in module_chunks:
            c.path = f"sklearn/{module}/{c.path}"
        chunks.extend(module_chunks)
    alias_map = build_alias_map(chunks)
    embeddings = EmbeddingRetriever(chunks, inheritance_aliases=True)
    reranker = CrossEncoderReranker(text_mode="signpost", alias_map=alias_map)
    return embeddings, reranker, alias_map, len(chunks)


st.set_page_config(page_title="sklearn-rag", page_icon="🔍")
st.title("sklearn-rag")
st.caption("Ask the scikit-learn codebase — answers with exact file/line "
           "citations. Strict Recall@5 0.76 · citation validity 0.99 "
           "(50-question benchmark).")

with st.expander("ℹ️ About this demo — what is scikit-learn? What is a chunk?"):
    st.markdown(
        "**scikit-learn** is Python's most widely used machine-learning "
        "library — RandomForest, LogisticRegression, GridSearchCV, "
        "StandardScaler and hundreds more estimators, built by a large "
        "open-source community. Its codebase is huge, and key logic often "
        "lives in parent classes (for example, `SGDClassifier` has no "
        "`fit` of its own; the loop is in `BaseSGD`).\n\n"
        "A **chunk** here is one unit of that code — a single class, "
        "function or method — stored with its file path, qualified name, "
        "exact line range, signature, docstring and source. This demo "
        "indexes **1,111 chunks** from four modules (ensemble, "
        "linear_model, preprocessing, model_selection).\n\n"
        "**What to ask:** code questions — *Where is GridSearchCV's fit "
        "loop implemented? How does train_test_split shuffle?* Every "
        "answer cites exact file/line ranges you can verify.\n\n"
        "**What it won't do:** general-knowledge questions (*What is "
        "machine learning?*) — by design it only answers from retrieved "
        "code, and refuses honestly instead of inventing an answer. "
        "Measured quality: strict Recall@5 0.76, citation validity 0.99 "
        "on a verified 50-question benchmark."
    )

embeddings, reranker, alias_map, n_chunks = load_pipeline()
st.success(f"{n_chunks} chunks indexed")

retrieval_only = st.toggle(
    "Retrieval only (no API key needed)",
    value=not bool(os.environ.get("GEMINI_API_KEY")))
question = st.text_input("Your question", placeholder=EXAMPLES[2])
st.caption("Try: " + " · ".join(EXAMPLES))

if st.button("Ask", type="primary") and question.strip():
    pool = embeddings.search(question, k=20)
    top = apply_method_boost(
        question, reranker.rerank(question, pool, k=20), alias_map)[:5]
    top_chunks = [c for c, _ in top]
    st.subheader("Retrieved chunks")
    for i, (c, score) in enumerate(top, start=1):
        st.markdown(f"{i}. **{c.qualified_name}** "
                    f"`[{c.citation}]` · score {score:.3f}")
    if retrieval_only:
        st.info("Retrieval-only mode: set GEMINI_API_KEY and turn the "
                "toggle off for cited answers.")
    else:
        with st.spinner("Generating cited answer…"):
            answer = generate_answer(question, top_chunks)
        st.subheader("Answer")
        st.markdown(answer)
        check = validate_citations(answer, top_chunks)
        st.metric("Citation check",
                  f"{len(check['valid'])}/{len(check['cited'])} valid")
        if check["hallucinated"]:
            st.warning(f"Hallucinated citations: {check['hallucinated']}")
