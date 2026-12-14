# OneMemory 0.3.0 benchmark

The comparison uses the 0.2.0 source at `e0242f9` and the 0.3.0 working tree on the same Apple Silicon Mac. Both versions ran the same benchmark code, including the production `hybrid_search` implementation from each version. Earlier benchmark reports used a separate approximation of hybrid ranking.

## Targeted recall checks

The synthetic project had 12 matching local facts and 100 shorter matching facts in another project. Separate fixtures exercised message budgets, extraction and retrieval with a warm server returning keyword results only.

| Check | 0.2.0 | 0.3.0 |
|---|---:|---:|
| Local results found | 0/12 | 12/12 |
| Foreign results returned to that project | 0 | 0 |
| Results returned for workspace-only search without a workspace | 10 | 0 |
| Example or suggestion texts promoted to facts | 6/6 | 0/6 |
| Genuine facts retained | 3/3 | 3/3 |
| Startup facts shown | 4 | 4 |
| Additional facts incorrectly flagged as shown | 4 | 0 |
| Copies of the same pytest command | 2 | 1 |
| Matching passage shown from the end of a long turn | No | Yes |
| Warm keyword-only match delivered | No | Yes |

These cases reproduce specific bugs. They do not estimate the false-positive rate in arbitrary conversations.

## Search quality and timing


Both builds ranked the expected fact first on 11 of 12 queries, including 5/5 exact searches and 6/7 paraphrases. Mean reciprocal rank was 0.938 and neither build returned the unrelated project's fact. The synthetic corpus has ten facts, so these figures describe this fixture only.

The table shows median milliseconds for two runs of the baseline and one run of the new version. The last two runs were consecutive, with 0.3.0 first. The machine was in normal use. Results vary with system load.

| Operation | 0.2.0 initial | 0.2.0 repeat | 0.3.0 |
|---|---:|---:|---:|
| Hybrid search, 12 queries | 28.27 | 18.39 | 16.82 |
| Direct warm socket, 20 trials | 16.47 | 16.30 | 21.04 |
| Prompt hook with warm socket, 20 trials | 137.22 | 126.94 | 135.55 |
| Session start, 20 trials | 148.66 | 86.74 | 95.02 |

The new version had a lower median hybrid search time and a higher median direct socket time. The measurements do not establish an overall speedup. All three tested MCP responses stayed below 7,500 characters. The largest measured response in 0.3.0 was 7,326 characters.

## Reproduction

Run from a checkout with the vector and development dependencies installed. The synthetic suite uses temporary databases and reuses the local embedding model cache. The reliability script simulates a keyword-only response. The timing suite exercises an actual local socket and stdio MCP process.

```sh
.venv/bin/python -m pytest tests -q
.venv/bin/python benchmarks/recall_reliability.py
.venv/bin/python benchmarks/run_benchmark.py --synthetic-only --iterations 20
```

For a baseline comparison, export commit `e0242f9` to a separate directory. Copy the current `benchmarks/_dataset.py`, `benchmarks/recall_reliability.py` and `benchmarks/run_benchmark.py` into that directory and use the same virtual environment for both runs. The hook scripts resolve Python from `.venv/bin/python` in each checkout.
