<div align=center>

# ✍️ Writer-R1


</div>

---

Writer-R1 is a toolkit for writing model experiments on JSONL benchmark data. It supports batch generation, checklist reviews, iterative revision, and score aggregation by domain and writing requirement.

## ✨ Core Features

- **Batch generation**: Read JSONL files and save model responses in batches.
- **Iterative revision**: Review each response against a checklist and revise it using the feedback.
- **Dual model setup**: Configure separate models for writing and review.
- **Multiple evaluation views**: Report overall scores, domain results, and style, format, and length scores.
- **Run history**: Save responses, review comments, scores, and errors for each round.
- **Excel export**: Export scores for multiple models to Excel.



## 📁 Project Structure

```text
Writer-R1/
├── benchmark_query/           # Writing queries, checklists, and requirement subsets
├── evaluator/                 # API and local Critic evaluators
├── src/llm/                   # Model interfaces for writing and review
├── generate_response.py       # Batch response generation
├── revise_with_rubric.py      # Iterative writing and review with one model
├── revise_with_rubric_dual.py # Iterative writing and review with separate models
├── evaluate_benchmark.py      # Automatic scoring against checklists
├── calculate_scores.py        # Aggregate scores and export to Excel
└── prompt.py                  # Evaluation prompts
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install openai requests tqdm jsonlines pandas openpyxl
```

Install these additional packages to use the local Critic model:

```bash
pip install vllm transformers
```

### 2. Configure Models

Set the API endpoint, API key, or model path in the relevant file:

| File | Purpose |
| --- | --- |
| `generate_response.py` | Model API for direct response generation |
| `src/llm/llm_api.py` | Single model interface for iterative writing and review |
| `src/llm/llm_api2.py` | Dual model interfaces and local service with an OpenAI compatible API |
| `evaluator/llm.py` | Scoring model accessed through an API |
| `evaluator/critic.py` | Local Critic model path |



### 3. Iterative Writing

```bash
python revise_with_rubric.py \
  --query_file benchmark_query/benchmark_all.jsonl \
  --output_folder outputs/reflection
```

To use separate models for writing and review:

```bash
python revise_with_rubric_dual.py \
  --query_file benchmark_query/benchmark_all.jsonl \
  --output_folder outputs/reflection_dual
```

For direct response generation without revision:

```bash
python generate_response.py \
  --query_file benchmark_query/benchmark_all.jsonl \
  --output_file outputs/responses.jsonl
```

### 4. Scoring and Aggregation

```bash
# Score responses against the checklist
python evaluate_benchmark.py \
  --evaluator claude \
  --input_file outputs/reflection/eval_data.jsonl \
  --output_file outputs/scores/reflection.jsonl

# Aggregate all score files in the directory
python calculate_scores.py \
  --score_dir outputs/scores \
  --output_excel outputs/writing_scores.xlsx
```


## 📄 License

This project is licensed under [Apache License 2.0](LICENSE).
