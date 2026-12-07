## Retrieval benchmark (10 questions, mode=hybrid, k=5)

| Collection | hit@1 | hit@3 | hit@5 | MRR | avg latency (ms) |
|---|---|---|---|---|---|
| manuals_512 | 0.70 | 0.80 | 0.90 | 0.770 | 2116 |
| manuals_256 | 0.70 | 0.90 | 0.90 | 0.767 | 2101 |

### Rank of the correct result per question ('-' = not in top-k)

| id | question | manuals_512 | manuals_256 |
|---|---|---|---|
| q1 | How do I check the engine oil level? | 1 | 1 |
| q2 | How do I jump-start the vehicle? | 1 | 1 |
| q3 | How do I change a flat tire? | 1 | 1 |
| q4 | What does the battery warning light mean? | 5 | 3 |
| q5 | Comment vérifier le niveau d'huile moteur ? | 1 | 1 |
| q6 | Comment démarrer le véhicule avec des câbles de démarrage ? | 2 | 3 |
| q7 | Que signifie le témoin de la batterie ? | 1 | 1 |
| q8 | What does P0420 mean? | 1 | 1 |
| q9 | Which code indicates a crankshaft position sensor A circuit  | 1 | 1 |
| q10 | My engine light is on and the scanner shows P0171 | - | - |

### Conclusion
- 512 and 256 tokens give equivalent retrieval on this set (MRR 0.770 vs 0.767, hit@5 0.90 for both). The sample (10 questions, 7 sensitive to chunk size) is too small to separate them.
- Chosen default: 512 tokens / 64 overlap (more context per chunk for the LLM). To be revisited with the S3 reranker and Ragas.
- Hybrid (dense + BM25, RRF) is required: dense alone cannot discriminate OBD codes (P0420 absent from dense top-5, rank 1 in hybrid).
- Known limitation: q10 ("...scanner shows P0171") fails in both collections, because the code is diluted by common words in the sentence. Mitigation under consideration: extract the code with a regex and boost/filter on chunk_id.
- Method note: gold pages for q3 and q7 were corrected after a first run (initial gold incomplete); pages verified by reading the PDF.