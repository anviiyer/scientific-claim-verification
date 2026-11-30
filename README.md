# Automated Scientific Claim Verification on SciFact

A three-stage pipeline that takes a short scientific claim, searches a corpus of 5,183 biomedical abstracts, picks out the sentences that act as evidence, and decides whether that evidence **supports** the claim, **contradicts** it, or **doesn't say enough** (NOT ENOUGH INFO).

The aim was not to beat published systems. It was to build the pipeline carefully, measure each stage honestly, and understand where and why it fails.

## Pipeline

```
Claim → Stage 1: Retrieval → Stage 2: Evidence extraction → Stage 3: Verdict → Label + confidence
        (top 3 abstracts)     (sentence-level scoring)        (3-way classifier)
```

| Stage | Input | Output | Method |
|---|---|---|---|
| 1. Retrieval | Claim | Top abstracts | BM25, dense search (all-MiniLM-L6-v2), or a hybrid of both |
| 2. Evidence extraction | Claim + each sentence of retrieved abstracts | Probability that each sentence is evidence | SciBERT fine-tuned as a binary classifier |
| 3. Verdict | Claim + chosen evidence sentences | SUPPORT / CONTRADICT / NOT ENOUGH INFO + confidence | RoBERTa-base fine-tuned as a 3-way classifier |

**How the stages connect:** we keep the top 3 abstracts from Stage 1, score every sentence in them, and pick the abstract containing the highest-scoring sentence. Only that abstract's sentences scoring at or above the cutoff go to the verdict model. If no sentence clears the cutoff, we skip Stage 3 and answer NOT ENOUGH INFO.

We built and tested each stage on its own first (using gold inputs), then chained them. This lets us measure how much each stage loses when the previous one is imperfect.

## Dataset

[SciFact](https://github.com/allenai/scifact): 1,409 expert-written claims paired with 5,183 biomedical abstracts. Each claim has evidence sentences marked inside the relevant abstracts and a label.

| Split | Claims | SUPPORT | CONTRADICT | NOT ENOUGH INFO |
|---|---|---|---|---|
| Train | 809 | 332 | 173 | 304 |
| Dev | 300 | 124 | 64 | 112 |
| Test | 300 | hidden | hidden | hidden |

- Test labels are held back for the public leaderboard, so **dev is our final evaluation set**.
- For training stages we split the train set 80/20 at the claim level. The 20% was used to pick the best epoch and tune thresholds.
- CONTRADICT is the minority label with evidence, so we use class weights and report per-label scores rather than accuracy alone.

## Methodology

### Stage 1: Retrieval

- **BM25:** `BM25Okapi` from `rank_bm25` with defaults (k1 = 1.5, b = 0.75). Lowercased, stopwords removed, no stemming. Each document is its title plus its sentences.
- **Dense:** `all-MiniLM-L6-v2` (384-dim, normalised, so dot product = cosine similarity). Each abstract is embedded once. The model only reads about the first 256 word pieces.
- **Hybrid:** Reciprocal rank fusion over each method's top 100, with score = 1 / (60 + rank) summed across lists. The constant 60 is the common default, not tuned.
- **Metric:** Recall@k on the 188 dev claims that have a correct abstract (NOT ENOUGH INFO claims excluded). A hit on any correct abstract counts.
- **Extra analysis:** We checked where BM25 and dense disagree, and split claims at the median word-overlap score to test whether dense search helps when claim and abstract use different wording.

### Stage 2: Evidence extraction

- **Data:** One row per (claim, sentence) for each correct abstract, labelled 1 if the sentence is annotated evidence. Only about 18% of rows are positive.
- **Baseline:** MiniLM cosine similarity between claim and sentence, with a cutoff tuned for F1.
- **Model:** `scibert_scivocab_uncased`, pairs truncated to 256 word pieces, AdamW at 2e-5, batch size 16, 3 epochs.
- **Imbalance:** Weighted cross-entropy with the evidence weight set to the non-evidence/evidence ratio (4.47).
- **Cutoff:** Swept from 0.02 to 0.98 on the checking set, best F1 gave a cutoff of 0.72, used everywhere downstream.

### Stage 3: Verdict prediction

- **Model:** `roberta-base` with a 3-way head. Input is claim + evidence text, truncated to 320 word pieces (evidence cut first).
- **SUPPORT / CONTRADICT training text:** all gold evidence sentences of the first correct abstract.
- **NOT ENOUGH INFO training text:** these claims have no evidence, and training on empty text would let the model learn "empty = NEI", which wouldn't transfer to the pipeline. So we used the two sentences most similar to the claim (by MiniLM) from the first cited abstract, or the top BM25 result if none is listed.
- **Training:** AdamW at 2e-5, batch size 16, 4 epochs, 10% linear warmup then linear decay, class-weighted loss. We kept the epoch with the best macro-F1.
- **Baselines:** majority label, claim-only (no evidence), and the main model without class weights.

### Ablations

Each ablation changes one thing and holds the rest fixed:

- Retrieval method (BM25 vs dense vs hybrid) in the full pipeline.
- Evidence extraction on vs off (off = a separate RoBERTa reading the whole top abstract at 512 word pieces).
- Per-stage loss: gold evidence vs gold abstract with predicted sentences vs full pipeline.
- Three random seeds (42, 1, 2) for the main verdict model.

## Results

All numbers are on the dev set.

### Retrieval (Recall@k)

| Method | @1 | @5 | @10 | @20 | @50 |
|---|---|---|---|---|---|
| BM25 | 0.718 | 0.894 | 0.941 | 0.957 | 0.963 |
| Dense | 0.628 | 0.878 | 0.920 | 0.957 | 0.984 |
| Hybrid | 0.723 | 0.920 | 0.957 | 0.968 | 0.989 |

Hybrid leads at every k, but with 188 claims its 1.6-point lead at k = 10 is about three claims, so it's a small edge rather than a clear win. BM25 is stronger at small k, dense catches up at larger k. Dense did not do better than BM25 on low-overlap claims, which went against our expectation. Combining the two helped most there.

### Evidence extraction

| Setting | Precision | Recall | F1 |
|---|---|---|---|
| Similarity baseline (gold abstracts) | 0.309 | 0.634 | 0.415 |
| SciBERT (gold abstracts) | 0.585 | 0.817 | 0.682 |
| SciBERT (top 3 retrieved abstracts) | 0.279 | 0.691 | 0.398 |

Training clearly beats the baseline. On retrieved abstracts, precision drops sharply because the extra abstracts add sentences that can be wrongly picked.

### Verdict prediction (given gold evidence)

| Model | Accuracy | Macro-F1 | CONTRADICT F1 |
|---|---|---|---|
| Majority label | 0.413 | 0.195 | 0.000 |
| Claim only | 0.410 | 0.410 | 0.373 |
| Evidence, no class weights | 0.630 | 0.551 | 0.196 |
| **Evidence, class weights (main)** | 0.617 | **0.609** | 0.491 |

Class weights trade a little accuracy for much better CONTRADICT performance. The claim-only model scoring 0.410 shows how much can be guessed from claim wording alone.

### How much each stage loses

| Setting | Accuracy | Macro-F1 |
|---|---|---|
| Gold evidence sentences | 0.617 | 0.609 |
| Gold abstract, predicted sentences | 0.520 | 0.516 |
| Full pipeline | 0.447 | 0.447 |

Evidence selection costs about 9.3 macro-F1 points and retrieval a further 6.9.

### Ablations (full pipeline)

| Ablation | Setting | Macro-F1 |
|---|---|---|
| Retriever | BM25 | 0.455 |
| Retriever | Dense | 0.482 |
| Retriever | Hybrid | 0.447 |
| Extraction | With (full pipeline) | 0.447 |
| Extraction | Without (whole top abstract) | 0.492 |

The retriever ranking here doesn't match Recall@k, and all three are within about 3.5 points, which is the same size as the seed-to-seed standard deviation. We don't read a winner into it. Removing extraction scored higher, but that setup also reads longer inputs, starts from one abstract instead of three, and never defaults to NEI, so it isn't a clean isolation of the extraction step.

### Seed variation (main verdict model)

| Seed | Accuracy | Macro-F1 |
|---|---|---|
| 42 | 0.617 | 0.609 |
| 1 | 0.553 | 0.546 |
| 2 | 0.583 | 0.551 |
| Mean ± SD | 0.584 ± 0.032 | 0.569 ± 0.035 |

Our main model (seed 42) sits on the favourable side of the spread, so differences smaller than about 3.5 points should be treated as ties.

## Error analysis

The full pipeline got 134 of 300 dev claims right. We assigned each of the 166 errors to the first applicable type:

| Error type | Claims |
|---|---|
| Right evidence, wrong label | 67 |
| Verdict given to a claim with no evidence | 62 |
| Retrieval failure | 16 |
| Wrong abstract chosen | 16 |
| Wrong sentences picked | 3 |
| No sentence picked | 2 |

Key takeaways:

- **The verdict step is the weakest link.** Even with gold evidence, macro-F1 is only 0.609.
- **CONTRADICT is over-predicted:** 131 predictions against 64 true claims, with only 36 of those 64 found. SUPPORT and CONTRADICT get confused often, often hinging on a single word such as an increase becoming a decrease.
- **NEI is under-recognised:** 62 of 112 NEI claims received a verdict, because the pipeline usually finds some sentence to pass on.
- **Retrieval and sentence selection** account for a smaller share of outright errors, though they still cost macro-F1.
- **Calibration:** the model is overconfident. Expected calibration error is 0.221, and average confidence is almost identical for right (0.628) and wrong (0.608) answers, so confidence says little about correctness.

We loosely mapped error types onto the intrinsic/extrinsic hallucination distinction from the literature (a wrong label on the right evidence is intrinsic-like, a verdict not backed by the right evidence is extrinsic-like). This is an organising lens, not a formal measurement.

## Limitations

- **Small evaluation set.** Everything is judged on 300 dev claims (188 with evidence). Dev was also used to choose the retriever, so retrieval numbers are slightly optimistic.
- **Few repeated runs.** Only the main verdict setup was run with multiple seeds.
- **Mostly default settings.** No tuning of learning rate, epochs, BM25 parameters or the RRF constant.
- **Simple text handling.** No stemming for BM25, and dense search ignores the tail of long abstracts.
- **Our NEI construction.** Using the two most claim-similar sentences as NEI evidence is reasonable but artificial, and we didn't test alternatives.
- **One abstract per claim.** Claims with evidence spread across several abstracts are only partly handled.
- **Scope.** Biomedical data, closed corpus, and no comparison against published SciFact systems.

## Running the code

Everything ran on a T4 GPU in Google Colab.

**Stack:** Python, PyTorch, Hugging Face `transformers`, `sentence-transformers`, `rank_bm25`, NLTK, scikit-learn. Mixed precision (fp16), seed fixed to 42.

**Data:** Download the official SciFact release files (`corpus.jsonl` and the claims files). We loaded these directly because the Hugging Face version relies on a loading script that current `datasets` versions refuse to run.

**Models:** `all-MiniLM-L6-v2`, `scibert_scivocab_uncased`, `roberta-base`.

## References

- Wadden et al. (2020). *Fact or Fiction: Verifying Scientific Claims.* EMNLP.
- Guan et al. (2024). *Language Models Hallucinate, but May Excel at Fact Verification.* NAACL.
- Ji et al. (2023). *Survey of Hallucination in Natural Language Generation.* ACM Computing Surveys.
- Beltagy et al. (2019). *SciBERT.* EMNLP-IJCNLP.
- Liu et al. (2019). *RoBERTa.* arXiv:1907.11692.
- Reimers & Gurevych (2019). *Sentence-BERT.* EMNLP-IJCNLP.
- Wang et al. (2020). *MiniLM.* NeurIPS.
- Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.*
- Cormack et al. (2009). *Reciprocal Rank Fusion.* SIGIR.
- Guo et al. (2017). *On Calibration of Modern Neural Networks.* ICML.
