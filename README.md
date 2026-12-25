# sklearn-rag

Retrieval-augmented QA over the scikit-learn codebase, with strict-recall evaluation and cited answers.

## Problem statement

Large open-source codebases such as scikit-learn contain thousands of
classes and functions spread across many modules, where key logic often
lives in parent classes or helper functions rather than in the class a
developer names — for example, `SGDClassifier` has no `fit` method of
its own; the fitting loop is implemented in `BaseSGD`. Keyword search
and manual browsing are slow and error-prone in such codebases, while
general-purpose LLM answers about code are frequently ungrounded,
citing files or lines that do not exist.

This project builds a retrieval-augmented generation (RAG) system that
answers natural-language questions about the scikit-learn codebase with
citations to exact file and line ranges, and measures its own
reliability: AST-based code chunking, embedding retrieval,
inheritance-aware aliasing, and cross-encoder reranking, evaluated on a
50-question benchmark using strict Recall@5, citation validity, and
faithfulness auditing.


## Results (50-question benchmark)

Best pipeline: alias-aware bge-small embeddings -> top-20 pool ->
alias-aware signpost cross-encoder rerank (ms-marco-MiniLM-L-6-v2) ->
method-boost post-rerank adjustment -> top 5 -> Gemini cited answer.

| Metric | Result |
|---|---:|
| Strict Recall@5 (expected symbol in top 5) | **0.76** (38/50) |
| Lenient Recall@5 (expected or acceptable) | 1.00 (50/50) |
| MRR (lenient, pre-method-boost pipeline) | 0.893 |
| Questions answered (not refused) | 42/50 |
| Expected symbol mentioned in answer | 50/50 |
| Citation validity | 182/184 = 0.99 |
| Faithfulness audit | 150 claims, 133 cited, identifier support 85/109 |

Key findings: hybrid TF-IDF fusion hurt (0.45 strict); signpost rerank
helped (0.55 -> 0.65); inheritance aliases in both stages helped most
(-> 0.70 on 20q, 0.72 on 50q); a method-boost post-rerank adjustment
(bonus 1.5 for method chunks whose class is named in the question,
penalty 0.5 for bare class chunks) lifted strict recall to 0.76 with
lenient recall unchanged. Remaining misses are mostly CV-variant
and parent-class `fit` methods. Citation failures are precision
(range slightly too short), not fabrication: no invented files or
symbols in 184 citations.

## How to use

**Setup (once):** Python 3.10+, clone scikit-learn next to this
project, install requirements, and get a free Gemini API key from
https://aistudio.google.com/apikey

```
git clone https://github.com/scikit-learn/scikit-learn.git
pip install -r requirements.txt
```

**Ask questions** (Windows Command Prompt; on macOS/Linux use
`export GEMINI_API_KEY=...` and forward slashes):

```
set GEMINI_API_KEY=your-key-here
python scripts\demo.py scikit-learn
```

Type questions in plain English — e.g. "Where is GridSearchCV's fit
loop implemented?" Each answer shows the retrieved chunks, a cited
answer, and a citation check. First run indexes 1,111 chunks (a few
minutes); later runs reuse the cache. `--retrieval-only` skips the
API and shows retrieval alone. One-off questions:
`python scripts\ask.py scikit-learn "your question"`.

**Who it's for:** new contributors and students onboarding to
scikit-learn, developers locating the real implementation behind a
public class (logic often lives in parent classes), and anyone who
wants LLM code answers they can verify line by line.

**Verify the quality yourself:**

```
python scripts\eval_method_boost.py scikit-learn
```

This sweeps the method-boost values; the chosen row (bonus 1.5,
penalty 0.5) should read strict Recall@5 0.76, lenient 1.00.
(The earlier alias pipeline without method-boost is
`scripts\eval_aliases.py scikit-learn --keep-classes --questions questions_expanded.jsonl`,
strict 0.72, lenient 1.00, lenient MRR 0.893.)

**Limits:** indexes 4 modules (ensemble, linear_model, preprocessing,
model_selection), not all of scikit-learn; explains code, does not
write or fix it; refuses honestly when retrieval misses instead of
inventing an answer.

## Demo

```
set GEMINI_API_KEY=your-key-here
python scripts\demo.py scikit-learn
```

Interactive: ask many questions, pipeline loads once. Add
`--retrieval-only` to skip the API and just see retrieved chunks.

**Web demo (Streamlit):**

```
set GEMINI_API_KEY=your-key-here
streamlit run streamlit_app.py
```

Opens in your browser: type a question, see the retrieved chunks
with citations, the cited answer, and the citation check. The
retrieval-only toggle works without an API key. The scikit-learn
clone must sit next to `streamlit_app.py` (folder named
`scikit-learn`), same as the CLI demo. First load indexes 1,111
chunks; the pipeline stays loaded between questions.

## Layout

```
src/chunker.py            AST chunker: one chunk per function/class/method
scripts/print_chunks.py   CLI to inspect chunks for a file or directory
src/hybrid_retriever.py   RRF fusion of TF-IDF + embedding rankings
scripts/eval_hybrid.py    hybrid eval, re-scores both retrievers in one run
src/reranker.py           cross-encoder reranking of a candidate pool
scripts/eval_rerank.py    embeddings vs emb+rerank vs hybrid+rerank eval
scripts/error_analysis.py trace strict misses through pool + rerank
scripts/eval_parent_context.py parent-context embedding experiment
src/inheritance.py        subclass alias map for base-class methods
scripts/eval_aliases.py   inheritance-aliases experiment
src/generator.py          cited answer generation (Gemini free tier)
src/faithfulness.py       claim/citation audit: does cited code support the claim?
scripts/faithfulness_audit.py  audit saved answers, write a human review sheet
src/method_boost.py       post-rerank bonus for named-class method chunks
scripts/eval_method_boost.py  method-boost sweep (headline 0.76 result)
scripts/demo.py           interactive demo, pipeline loads once
streamlit_app.py          Streamlit web demo: question -> chunks -> cited answer
scripts/ask.py            end-to-end: question -> retrieved chunks -> cited answer
eval/questions_expanded.jsonl 50-question benchmark (expected + acceptable symbols)
eval/seed_questions.jsonl original 5 seed questions
eval/pinned_commit.txt    record the scikit-learn commit your eval is valid against
tests/test_chunker.py     smoke tests for the chunker
```

## Design decisions baked in

- **Chunk by code structure, not characters.** Python's `ast` module; each chunk carries
  file path, qualified name, line span, signature, and docstring — enabling file-and-line
  citations and symbol-level evaluation.
- **Expected + acceptable symbols.** In sklearn the obvious chunk is often wrong (shared logic
  lives in parent classes/helpers). Every eval question records both, so Week 3 metrics stay honest.
- **Index broadly, evaluate narrowly.** Index `sklearn/` Python source (excluding tests,
  vendored and generated code); build the eval set around `ensemble`, `linear_model`,
  `preprocessing`, `model_selection` first.

