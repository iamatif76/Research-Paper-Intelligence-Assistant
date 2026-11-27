# Evaluation Methodology — Research Paper Intelligence Assistant (RAG)

## 1. Objective

The evaluation module (`modules/evaluator.py` and `pages/6_Model_Evaluation.py`) measures retrieval accuracy, citation integrity, answer faithfulness, relevance, and latency empirically on uploaded research papers. **No performance metrics are hardcoded or simulated.**

## 2. Measured Metrics

### A. Retrieval Quality
For each evaluation question $q$ with expected source document(s) $D_q$ and expected domain keywords $W_q$, a chunk is counted as relevant if it belongs to a document in $D_q$ and contains at least one expected keyword (when specified):

1. **Precision@K**:
   $$\text{Precision@K} = \frac{|\{\text{relevant chunks in top } K\}|}{K}$$
2. **Recall@K**:
   $$\text{Recall@K} = \frac{|\{d \in D_q : d \text{ appears among relevant top } K \text{ chunks}\}|}{|D_q|}$$
3. **Mean Reciprocal Rank (MRR)**:
   $$\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q}$$
   where $\text{rank}_q$ is the 1-based position of the first relevant chunk (or $0$ if none in top-$K$).

### B. Citation Quality
4. **Citation Correctness Rate**:
   $$\text{Citation Correctness} = \frac{\text{Verified Citations}}{\text{Total Extracted Citations}}$$
   where a citation is *verified* only if the paper exists in SQLite, `1 <= page <= page_count`, and `(doc_id, page)` was present in the retrieved evidence.
5. **Citation Completeness**:
   Fraction of evaluated responses that contain at least one verified citation.

### C. Answer Quality & Grounding
6. **Answer Relevance**:
   Weighted combination ($0.65 \times \text{cosine\_sim}(\text{reference/question}, \text{answer}) + 0.35 \times \text{keyword\_coverage}$) computed with the active Sentence Transformers embedding model.
7. **Faithfulness to Retrieved Evidence**:
   Each sentence in the generated answer is embedded and compared against all retrieved chunks; the faithfulness score is the mean maximum cosine similarity across answer sentences.

### D. Latency
8. **Average Retrieval Time (s)** and **Average Total Response Time (s)** measured using `time.perf_counter()`.

## 3. Running Evaluations

1. Upload your research papers in the **Research Library**.
2. Open **Model Evaluation** in the Streamlit sidebar.
3. Choose auto-generated cases from your library, `data/eval_dataset.json`, or custom JSON test cases.
4. Run either **Retrieval-Only** (no LLM required) or **Full End-to-End RAG** evaluation.
5. Inspect per-question results, Plotly charts, and historical runs saved in SQLite.

