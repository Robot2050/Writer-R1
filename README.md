<h1 align=center>
    Writer-R1: Catalyzing Open-Ended Generation via Dynamic Rubric Mining
</h1>

A single drafting pass can leave omissions and inconsistencies in open-ended generation, even when the text is fluent. Human writing interleaves planning, drafting, and revision, whereas standard autoregressive decoding does not revisit earlier passages after inspecting the completed draft. Writer-R1 introduces task-specific guidance into both generation and training through dynamically mined rubrics.

**Inductive Rubric Generation (IRG)** discovers and consolidates task requirements, then uses controlled revisions to infer the conditions separating partial from fuller satisfaction. The resulting criteria guide demonstration selection, condition generation, define reinforcement learning rewards, and support iterative revision. For new requests, RubricGen-4B supplies the criteria used to condition the writer.

This repository provides utilities for corpus expansion, supervised fine-tuning, Group Sequence Policy Optimization, response generation, rubric-guided revision, and WritingBench evaluation.

## 🎯 Who Should Pay Attention to Our Work?

* **Researchers in Open-Ended Generation:** A fluent draft can still omit evidence, leave claims unsupported, or drift from the intended audience. Writer-R1 connects task requirements with observable indicators of fulfillment, giving generation and revision a more precise basis than broad qualities such as clarity or depth.
* **RL Practitioners on Non-Verifiable Tasks:** Mathematical answers and code can be checked automatically, but writing quality cannot be reduced to a single correctness test. Writer-R1 derives sequence-level rewards from stored rubrics and optimizes them with GSPO, without training a separate reward network.
* **LLM Evaluation Researchers:** The resulting criteria improve direct answering across six target writers in fixed-parameter revision experiments. Improvements are also consistent across four LLM evaluators and independent assessment by four experts.
* **Developers of Efficient LLMs:** At the 4B and 8B scales, Writer-R1 surpasses general-purpose models above 100B parameters and a 32B writing specialist on WritingBench. The complete system takes only the user request, with RubricGen-4B providing criteria before the writer generates one response.

## ✨ Core Contributions

1. **Inductive Rubric Generation**

   IRG represents each task-specific rubric as `R(q) = {(d_k, a_k, B_k)}`, where dimensions, assessment scopes, and scoring descriptions vary with the request. Requirement discovery and consolidation establish complementary assessment targets. Verified local revisions then reveal the evidence separating successive levels of satisfaction, allowing IRG to refine scoring descriptions while preserving dimension identities and score intervals.

2. **One Specification for Generation and Reward**

   During training, the writer receives `x_q = q ⊕ serialize(R(q))`, so its input contains the same criteria used for supervision. The rubric selects SFT demonstrations and defines the RL reward `r(q,y) = Σ s_k(y,q) / Σ s_k^max`. Each stored rubric remains fixed across sampled responses and policy updates for its prompt, keeping the assessment basis stable throughout optimization. The same form of dimension-specific feedback guides successive drafts during revision.

3. **A 19K Prompt and Rubric Corpus with SFT and GSPO**

   The 6K LongWrite prompts are expanded with Qwen3-32B through length-aware reconstruction and reconstruction with length recovery. Manual review examines task clarity, contextual coherence, constraint consistency, and usable length. Candidates are screened against WritingBench and HelloBench at a 0.10 token-trigram overlap threshold. SFT uses 15K prompts with the highest-scoring original response among five candidates, and RL continues on approximately 4K prompts with groups of eight responses and dynamic resampling. All 19K prompt and rubric pairs support RubricGen-4B.

4. **RubricGen-4B and Guided Generation**

   RubricGen-4B learns the request-to-rubric mapping and predicts assessment dimensions, scopes, and scoring descriptions for unseen requests. Its output is concatenated with the request before writer generation, preserving the input structure used during training without repeating offline mining. The main benchmark comparison uses one writer response per request, while the revision experiments test the same criteria as feedback for six fixed writers.

## 📊 Results

WritingBench contains 1,000 requests spanning six domains and 100 subdomains and is scored by its dedicated critic. HelloBench covers five long-form tasks and is evaluated with DeepSeek-V3.2-Exp using the benchmark evaluation program.

| Model | WritingBench | HelloBench |
| --- | ---: | ---: |
| Qwen3-4B | 0.681 | 0.641 |
| **Writer-R1-4B** | **0.868** | **0.706** |
| Qwen3-8B | 0.713 | 0.682 |
| **Writer-R1-8B** | **0.877** | **0.740** |

* **WritingBench:** Writer-R1 improves over its 4B and 8B backbones by **0.187** and **0.164**, corresponding to relative gains of **27.5%** and **23.0%**. Both variants exceed LongWriter-Zero-32B at 0.802 and Kimi-K2 at 0.859, with gains across all six domains and every reported requirement metric relative to their backbones.
* **HelloBench:** Writer-R1-4B improves from 0.641 to 0.706, and Writer-R1-8B improves from 0.682 to **0.740**. Each variant improves on four of five tasks. The 8B model leads the evaluated systems overall, exceeding LongWriter-Zero-32B by 0.027 with responses that are 32% shorter on average.
* **Training Stages:** At 4B, the backbone, SFT, and SFT+RL scores on WritingBench are 0.681, 0.821, and 0.868. At 8B, they are 0.713, 0.834, and 0.877. RL adds **0.047** and **0.043**, or 5.7% and 5.2% relative to the corresponding SFT checkpoints. Both trained checkpoints use RubricGen-4B criteria at evaluation, while the backbone comparison reflects the combined effect of training and rubric conditioning.
* **Rubric Construction under a Fixed Revision Budget:** All variants begin at 0.859. After four Kimi-K2 revisions, the initial specification A, budget-matched conventional refinement B, and full IRG C score 0.893, 0.896, and **0.904**, with gains of 0.034, 0.037, and 0.045. Full IRG produces a 21.6% larger final improvement than conventional refinement and remains strongest after every revision.
* **Robustness across Evaluators:** Writer-R1-8B ranks first overall under DeepSeek-V3.2-Exp, Qwen3-235B-A22B, GLM-5.1, Kimi-K2, and human assessment. Average scores from four experts rise from 0.546 to **0.709** at 4B and from 0.592 to **0.748** at 8B.
* **Cross-Writer Transfer:** Rubric-guided revision improves on direct answering for all six target writers. RubricGen-4B improves these writers by 0.016 to 0.069 and matches or exceeds human-curated guidance on four targets. Source rankings vary across writers, indicating that transfer performance depends on both the criteria and the target model.

## 🛠️ Quick Start

### Installation

Response generation and evaluation use vLLM, Transformers, an OpenAI-compatible client, jsonlines, and pandas. Training uses LLaMA-Factory for SFT and MS-Swift with DeepSpeed ZeRO-3 for RL.

```bash
pip install vllm transformers openai requests jsonlines pandas tqdm
pip install llamafactory ms-swift deepspeed
```

Before running, configure model paths, API endpoints, and credentials in the relevant scripts and launch configurations. API wrappers are located in `src/llm/` and `evaluator/`.

### Corpus Expansion

The expansion utilities reconstruct writing prompts while preserving the broad task type, language, and comparable difficulty. The iterative variant additionally recovers context and detail when a reconstruction becomes too short.

```bash
python expand_corpus.py \
    --query_file prompts.jsonl \
    --output_folder data/output

python expand_corpus_cycle.py \
    --query_file prompts.jsonl \
    --output_folder data/output_cycle
```

### Guided Response Generation and Rubric-Guided Revision

Writer-R1 and rubric-conditioned SFT checkpoints receive the request concatenated with criteria predicted by RubricGen-4B. Original Qwen3 backbones receive the request alone. The generic generation script reads the `query` field, so prepare each model input according to this protocol before response generation. The 4B and 8B designations refer to the writer, and both are paired with the 4B rubric generator.

```bash
# Generate responses from prepared model inputs
python generate_response.py \
    --query_file benchmark_query/benchmark_all.jsonl \
    --output_file responses.jsonl

# Iterative revision with a single model
python revise_with_rubric.py \
    --query_file benchmark_query/benchmark_all.jsonl \
    --output_folder runs/single_model

# Iterative revision with separate writer and reviewer models
python revise_with_rubric_dual.py \
    --query_file benchmark_query/benchmark_all.jsonl \
    --output_folder runs/writer_reviewer
```

The revision protocol permits an initial draft followed by at most four revisions. A normalized rubric score of 0.9 triggers acceptance; otherwise, the highest-scoring draft is returned. Model parameters remain fixed throughout revision.

### WritingBench Evaluation

```bash
# Score responses against the benchmark criteria
python evaluate_benchmark.py \
    --evaluator critic \
    --query_criteria_file benchmark_query/benchmark_all.jsonl \
    --input_file responses.jsonl \
    --output_file eval/scores.jsonl

# Aggregate overall, domain, and requirement scores into Excel
python calculate_scores.py \
    --score_dir eval/ \
    --output_excel results.xlsx
```

The benchmark JSONL files store evaluation criteria under the `checklist` field. `Example.json` illustrates the request, criteria, and response data format. The evaluation scripts score existing responses against these stored criteria.

### Training

```bash
# Stage 1: full-parameter SFT with LLaMA-Factory
bash train_bash1/full_sft_qwen3.sh

# Stage 2: GSPO with MS-Swift; start the rollout server first
bash train_bash2/vllm_qwen3.sh
bash train_bash2/gspo_qwen3.sh
```

The supplied launch configurations target Qwen3-4B by default. Set the corresponding Qwen3-8B checkpoint and output paths to train the 8B variant. Configure the SFT dataset in LLaMA-Factory and the RL dataset path in `train_bash2/gspo_qwen3.sh` before launching training.

During SFT and RL, each training input contains the request and its serialized rubric. `train_bash2/reward.py` implements the MS-Swift reward plugin. It scores each sampled response against the stored rubric, sums valid dimension scores and their maxima, and returns their ratio clipped to `[0, 1]`.

Key settings reported in the paper:

| Setting | Value |
| --- | --- |
| SFT / RL allocation | 15K / approximately 4K instances |
| Teacher candidates per SFT prompt | 5 Qwen3-32B responses |
| Training content and reward evaluator | Qwen3-32B |
| SFT learning rate / epochs | 1e-5 / 1 |
| SFT sequence cutoff | 16,384 tokens |
| SFT warm-up / validation fraction | 0.10 / 0.002 |
| RL learning rate / epochs | 1e-6 / 2 |
| RL maximum input length | 8,192 tokens |
| Group size / dynamic resampling | 8 responses / up to 3 attempts |
| GSPO clipping offsets | ε = 3e-4, ε_high = 4e-4 |
| KL coefficient / maximum gradient norm | 0.01 / 1.0 |
| Rollout decoding | temperature 1.0, top-p 0.9, top-k 50, max 4,096 tokens |
| Evaluation conditioning | Request plus RubricGen-4B criteria for SFT and Writer-R1 |
| Benchmark decoding | float16, temperature 0.7, top-p 0.8 |
| Precision and parallelism | bf16, DeepSpeed ZeRO-3, NVIDIA A800 80GB |

## 📁 Repository Structure

```text
├── expand_corpus.py               # Prompt expansion
├── expand_corpus_cycle.py         # Iterative expansion with length recovery
├── generate_response.py           # Direct benchmark inference
├── revise_with_rubric.py          # Rubric-guided revision with a single model
├── revise_with_rubric_dual.py     # Revision with separate writer and reviewer models
├── evaluate_benchmark.py          # Criterion-level scoring of benchmark responses
├── calculate_scores.py            # Overall, domain, and requirement aggregation
├── prompt.py                      # Evaluation prompt and scoring rules
├── Example.json                   # Example request, criteria, and response
├── benchmark_query/               # WritingBench prompts and requirement subsets
├── evaluator/                     # Critic and LLM scoring clients
├── src/llm/                       # OpenAI-compatible API wrappers
├── train_bash1/                   # SFT launcher and LLaMA-Factory configuration
└── train_bash2/                   # GSPO launcher, reward plugin, and rollout server
```

## 📄 License

Writer-R1 is released under the [Apache 2.0 License](./LICENSE).
