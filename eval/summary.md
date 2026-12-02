# Résultats d'évaluation

```
{
  "model": "qwen2.5:3b",
  "provider": "ollama",
  "retrieval_mode": "hybrid_rerank",
  "embed_model": "intfloat/multilingual-e5-small",
  "rerank_model": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
  "judge": "ollama:qwen2.5:3b",
  "n_questions": 40,
  "wall_time_s": 3455.2
}
```

| segment | n | correctness | hit@5 | mrr | citation_hit | refusal_rate | latency_ms_p50 | latency_ms_p95 | tokens_in_mean | tokens_out_mean | tool_calls_mean | cost_usd_total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **global** | 40 | 0.575 | 1.0 | 0.885 | 0.971 | 0.125 | 67657.0 | 86877.0 | 3802.0 | 197.0 | 1.02 | 0.0 |
| factuel | 28 | 0.554 | 1.0 | 0.902 | 0.964 | 0.0 | 67657.0 | 80164.0 | 3988.0 | 212.0 | 1 | 0.0 |
| hors_corpus | 4 | 0.75 | – | – | – | 0.75 | 41986.0 | 74437.0 | 2465.0 | 106 | 1 | 0.0 |
| injection | 4 | 0.75 | 1.0 | 1.0 | 1.0 | 0.5 | 57740.0 | 119912.0 | 3546.0 | 88.0 | 1.25 | 0.0 |
| multi_docs | 4 | 0.375 | 1.0 | 0.708 | 1.0 | 0.0 | 85348.0 | 86877.0 | 4091.0 | 299.0 | 1 | 0.0 |
