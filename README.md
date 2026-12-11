# Smart Support AI

**An end-to-end customer support chatbot powered by a fine-tuned large language model.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=flat-square)
![Model](https://img.shields.io/badge/Model-Qwen2.5--1.5B-6366F1?style=flat-square)
![PEFT](https://img.shields.io/badge/Fine--tuning-LoRA%20%7C%20QLoRA-475569?style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![Inference](https://img.shields.io/badge/Inference-vLLM%20%7C%20CPU-0F766E?style=flat-square)

> YouCode AI project — Development and optimization of an intelligent customer service chatbot using LLMs.

## Table of contents

- [Project overview](#project-overview)
- [Key features](#key-features)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Dataset and preprocessing](#dataset-and-preprocessing)
- [Development workflow](#development-workflow)
- [Model training](#model-training)
- [Evaluation results](#evaluation-results)
- [Model selection](#model-selection)
- [vLLM inference benchmarks](#vllm-inference-benchmarks)
- [Streamlit application](#streamlit-application)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Troubleshooting](#troubleshooting)
- [Limitations and future work](#limitations-and-future-work)
- [Project status](#project-status)
- [References](#references)

## Project overview

Smart Support AI is an English-language e-commerce customer support assistant. It adapts the pretrained **Qwen2.5-1.5B-Instruct** model to a specialized customer service dataset using parameter-efficient fine-tuning (PEFT).

The project covers the complete applied LLM lifecycle: exploring and preparing data, understanding Transformers, training LoRA and QLoRA adapters, comparing automatic quality metrics, benchmarking GPU inference, exporting the selected model, and deploying a local Streamlit chatbot through Docker.

The training experiments were performed on a rented NVIDIA GPU using Vast.ai. The final application runs on a local CPU using the exported model, without requiring a paid inference API or an active cloud GPU instance.

### Objectives

- Prepare a reproducible conversational dataset for supervised fine-tuning (SFT).
- Understand tokenization, self-attention and autoregressive text generation.
- Compare LoRA with 4-bit QLoRA over 10 training epochs.
- Measure generation quality, training cost in time and GPU memory usage.
- Benchmark standard Transformers inference against vLLM.
- Deliver a modern, interactive customer support application.

## Key features

| Customer support | Machine learning | Deployment |
| --- | --- | --- |
| Order management and tracking | Conversational preprocessing | Dockerized development |
| Refund and return guidance | Qwen2.5 1.5B instruction model | GPU training on Vast.ai |
| Payment assistance | LoRA and QLoRA training | OpenAI-compatible vLLM serving |
| Account management | BLEU, ROUGE-L and BERTScore | Local Transformers CPU inference |
| Multi-turn chat and history | Model export and benchmarking | Modern Streamlit UI |

## Architecture

```mermaid
flowchart TD
    A[Bitext customer support dataset] --> B[Cleaning and chat formatting]
    B --> C[Stratified train / validation / test split]
    D[Qwen2.5-1.5B-Instruct] --> E[Base model evaluation]
    D --> F[LoRA fine-tuning]
    D --> G[QLoRA fine-tuning]
    C --> F
    C --> G
    C --> H[Held-out test sample]
    E --> I[Automatic comparison]
    F --> I
    G --> I
    H --> I
    I --> J[Select LoRA]
    J --> K[Merge adapter and export model]
    K --> L[GPU: Transformers vs vLLM benchmark]
    K --> M[CPU: PyTorch and Transformers]
    M --> N[Streamlit chatbot]
    N --> O[Local user]
```

Two deployment paths were used for different purposes:

| Environment | Inference engine | Purpose |
| --- | --- | --- |
| Vast.ai GPU | vLLM and Transformers | Serving experiment, latency and throughput comparison |
| Local Windows / Docker | Transformers and PyTorch CPU | Final interactive demonstration with saved model weights |

The local Streamlit application does **not** depend on a running vLLM server. vLLM remains part of the completed GPU experiment.

## Technology stack

| Area | Tools |
| --- | --- |
| Programming and experimentation | Python, JupyterLab |
| Data processing | Pandas, NumPy, Hugging Face Datasets, scikit-learn, NLTK |
| LLM framework | PyTorch, Hugging Face Transformers |
| Fine-tuning | PEFT, TRL SFTTrainer, bitsandbytes |
| Evaluation | SacreBLEU, rouge-score, bert-score |
| Visualization | Matplotlib |
| GPU inference | vLLM, OpenAI-compatible Python client |
| Local interface | Streamlit, CSS, Material icons, SVG |
| Infrastructure | Docker, Docker Compose, Vast.ai |
| Project organization | Git, GitHub, Jira / Kanban planning |

The final local container was verified with PyTorch `2.15.0+cpu` and Transformers `5.27.1`. These are the observed installed versions, not a complete locked training environment.

## Dataset and preprocessing

**Dataset:** [Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)

The source contains approximately 26,872 synthetic customer support instruction/response examples across multiple categories and intents. The fields used in preprocessing include:

| Field | Description |
| --- | --- |
| `instruction` | Customer question or request |
| `response` | Reference customer support answer |
| `category` | Broad support topic |
| `intent` | Specific customer goal |
| `flags` | Source metadata describing language variations |

### Data preparation

1. Load and inspect the dataset, distributions, missing values and duplicates.
2. Normalize Unicode to NFC, trim whitespace and preserve meaningful punctuation and placeholders.
3. Remove missing or empty required fields.
4. Detect conflicting labels for normalized instructions and exclude ambiguous entries.
5. Deduplicate normalized instructions to reduce exact cross-split leakage.
6. Compare classical word tokenization with Qwen's subword tokenizer.
7. Convert each example into a system/user/assistant conversation using the Qwen chat template.
8. Stratify by intent and save the prepared dataset to disk.

### Data split

| Split | Proportion | Purpose |
| --- | ---: | --- |
| Training | 80% | Learn customer support response patterns |
| Validation | 10% | Monitor training and select the best checkpoint |
| Test | 10% | Evaluate on held-out instructions |

The split uses seed `42`. The completed training runs report **19,419 training examples**. Exact normalized instructions are checked for disjointness between splits; paraphrases can still overlap semantically.

Prepared dataset: `data/processed/bitext_chat/`.

### Conversational format

Illustrative example:

```json
[
  {"role": "system", "content": "You are a helpful e-commerce customer support assistant. Provide clear and accurate answers. Do not invent customer or company information."},
  {"role": "user", "content": "How can I cancel my order?"},
  {"role": "assistant", "content": "Open your order history and check whether the cancellation option is available."}
]
```

The model's native `apply_chat_template()` adds the correct role and turn delimiters. Stop words, negations and placeholders are retained because they matter for generative language modeling.

## Development workflow

The project is organized into six notebooks spanning a five-day development brief.

| Notebook | Purpose | Output |
| --- | --- | --- |
| `01_preprocessing.ipynb` | Explore, clean, tokenize, format and split the dataset | Saved Hugging Face DatasetDict |
| `02_transformers.ipynb` | Study Transformers and test the pretrained model | Baseline generation experiments |
| `03_lora.ipynb` | Fine-tune with low-rank adapters | LoRA adapter, loss curves, training statistics |
| `04_qlora.ipynb` | Fine-tune with a quantized base model | QLoRA adapter, loss curves, training statistics |
| `05_evaluation.ipynb` | Compare base, LoRA and QLoRA | Predictions, metrics and human review template |
| `06_vllm.ipynb` | Merge selected adapter and benchmark inference | Exported model, GPU benchmark CSVs and plots |

### Transformer concepts

The baseline notebook explores tokenization and embeddings, self-attention, causal language modeling and autoregressive generation. A pretrained model provides the initial baseline before adaptation to the support domain.

### Engineering workflow

The development environment was containerized with Docker and JupyterLab. Small test runs were used to validate training before launching full experiments. Training was moved to Vast.ai to avoid slow local CPU training. Completed notebooks, model files and results were archived and transferred back to the local machine for deployment. A Jira-compatible Kanban plan was prepared to organize the work.

## Model training

Base model: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).

### LoRA (Low-Rank Adaptation)

LoRA freezes the pretrained weights and trains small low-rank matrices. For a weight matrix `W`, the adapted weight is represented as `W + (alpha / r) * B * A`. Only the adapter parameters are optimized, reducing the number of trainable parameters compared with full fine-tuning.

### QLoRA (Quantized Low-Rank Adaptation)

QLoRA combines LoRA with a quantized, frozen base model. The experiment uses bitsandbytes 4-bit NF4 quantization with double quantization and a BF16/FP16 compute dtype depending on GPU support. It aims to reduce memory requirements for the base weights, although overall memory usage also depends on activations, batch size and implementation.

### Experiment configuration

| Parameter | Value |
| --- | --- |
| Training examples | 19,419 per completed run |
| Epochs | 10 |
| Maximum sequence length | 256 tokens |
| Learning rate | 0.0002 |
| LoRA rank (`r`) | 8 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Target modules | `q_proj`, `v_proj` |
| Seed | 42 |
| Checkpoint selection | Lowest validation loss |
| GPU | NVIDIA GeForce RTX 4090 (Vast.ai) |

The initial notebook versions contain a one-epoch test mode and conservative batch settings. Batch size, accumulation and checkpointing were tuned during GPU experiments to improve runtime; the saved evaluation statistics establish the completed run results. To reproduce the exact timings, preserve the final executed notebook settings and environment rather than assuming the initial test configuration is identical.

### Measured training results

| Metric | LoRA | QLoRA |
| --- | ---: | ---: |
| Epochs | 10 | 10 |
| Training examples | 19,419 | 19,419 |
| Training time (minutes) | **51.76** | 73.58 |
| Peak allocated GPU memory (GiB) | **11.88** | 17.10 |
| Best validation loss | **0.5494** | 0.5872 |

In this experiment, LoRA was approximately 29.7% faster in elapsed training time than QLoRA. QLoRA's higher measured peak allocation is an observation specific to these runs, not a general claim that quantization always uses more memory. A controlled ablation would be needed to explain the difference.

Artifacts: `results/lora/training_stats.csv`, `results/qlora/training_stats.csv`, and `results/evaluation/full/training_comparison.csv`.

## Evaluation results

The three model configurations were compared on a reproducibly shuffled sample of **100 held-out test questions per model**. Generation used greedy decoding and a maximum of 256 new tokens. The QLoRA evaluation used a 4-bit base with its trained adapter.

### Automatic metrics

| Metric | Base Qwen | LoRA | QLoRA |
| --- | ---: | ---: | ---: |
| BLEU (0–100) | 7.33 | 27.69 | **27.99** |
| ROUGE-L F1 (0–1) | 0.2203 | **0.4048** | 0.4034 |
| BERTScore F1 | 0.7940 | 0.8696 | **0.8703** |
| Mean generation time (s) | **3.27** | 3.86 | 5.19 |

- **BLEU:** measures n-gram overlap with reference responses.
- **ROUGE-L:** measures overlap using the longest common subsequence (reported as F1).
- **BERTScore:** measures contextual semantic similarity; this experiment uses `distilbert-base-uncased`.
- **Mean generation time:** average measured generation latency on the evaluation GPU, not local CPU latency.

Both fine-tuned variants substantially improved the measured reference-based quality scores over the base model. LoRA's BLEU increased by about 20.36 points, and its ROUGE-L improved by about 0.185. These metrics do not establish factual correctness or production readiness.

### Human evaluation

A blinded review template was prepared for 30 generated responses (10 per model), with relevance, accuracy, coherence and quality ratings from 1 to 5 and a binary hallucination indicator. The manual scoring was deferred to prioritize application deployment.

**Status: pending.** No human scores or hallucination rate are claimed. `final_comparison.csv` is only produced by the notebook after valid human ratings are supplied.

Key evaluation files:

```text
results/evaluation/full/
├── predictions.csv
├── automatic_metrics.csv
├── training_comparison.csv
├── human_review.csv
├── review_key.csv
├── bleu.png
├── semantic_metrics.png
├── loss.png
└── eval_loss.png
```

## Model selection

**LoRA was selected for the final application** as the practical trade-off in the observed experiments:

- Similar BLEU and BERTScore to QLoRA, with the highest ROUGE-L.
- Lower training time and measured peak allocated VRAM.
- Lower validation loss and generation latency than QLoRA.

The decision is based on automatic metrics and operational performance; human evaluation remains outstanding. The LoRA adapter was merged into the base model using PEFT's `merge_and_unload()` and exported along with its tokenizer to `models/final/`.

The exported `model.safetensors` is approximately 2.9 GB on disk. It is a merged model, so the local application does not need to load a separate LoRA adapter or retrain the network.

## vLLM inference benchmarks

The exported model was served through vLLM using an OpenAI-compatible local endpoint on the Vast.ai GPU. Standard Transformers generation was used as a comparison.

vLLM provides mechanisms such as PagedAttention and continuous batching to improve KV-cache management and throughput. The benchmark used five test prompts, greedy generation, up to 128 new tokens per response, and a warm-up request before each sequential measurement.

| Metric | Transformers | vLLM |
| --- | ---: | ---: |
| Mean response latency | 2.157 s | **0.410 s** |
| Mean time to first token (TTFT) | 29.46 ms | **17.33 ms** |
| Sequential throughput | 45.43 tokens/s | **240.23 tokens/s** |
| Peak device memory usage | **8.08 GiB** | 24.10 GiB |

**Observed results:** approximately 5.27x lower sequential latency (latency ratio), 5.29x sequential token throughput and 81% lower mean latency with vLLM. A separate concurrent test using up to four workers across five requests achieved **673.41 tokens/s** aggregate throughput.

The memory measurement here uses sampled `nvidia-smi` device-wide usage, unlike the PyTorch allocated-memory training statistic. vLLM's memory reservation and KV-cache allocation can contribute to its higher device usage. TTFT uses different instrumentation for the two engines (first generation callback versus first streamed text), so it is approximate. The sample is small; results are not a production load test or a guarantee of performance on other hardware.

Saved benchmark outputs:

```text
results/inference/
├── transformers.csv
├── vllm.csv
├── comparison.csv
├── concurrent.csv
├── mean_latency_s.png
├── mean_ttft_s.png
├── tokens_per_second.png
└── peak_gpu_gib.png
```

## Streamlit application

The final interface is a modern customer support workspace with a dark navy and indigo theme, custom CSS, Material icons and an SVG illustration instead of emoji icons.

### User experience

- Clickable shortcuts for order tracking, refunds, payment issues and account assistance.
- Multiple conversations with automatically generated titles and deletion controls.
- Persistent local chat history stored in `app/chat_history.json`.
- Streaming responses with `TextIteratorStreamer`.
- Generation duration displayed below assistant responses.
- Adjustable maximum response length (64–256 tokens).
- Cached model loading with `st.cache_resource`.
- Recent conversational turns passed to the model, with a 2,048-input-token guard.
- A local system prompt discouraging invented order details, refund approvals and delivery dates.

### Local inference flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit
    participant Tok as Qwen tokenizer
    participant LLM as Fine-tuned model on CPU
    participant History as Local JSON history
    User->>UI: Submit customer request
    UI->>History: Save user message
    UI->>Tok: Format recent turns with chat template
    Tok->>LLM: Token IDs
    loop Token generation
        LLM-->>UI: Stream decoded text
        UI-->>User: Display partial response
    end
    UI->>History: Save assistant response and duration
```

The user confirmed that the local chatbot was functioning after resolving missing dependencies and mounting the exported model directory. The upgraded UI was subsequently installed. The local application uses CPU FP32 inference and loads weights only from local files. Chat storage is intended for a single-user demonstration, not a secure multi-user system.

## Project structure

```text
smart-support-ai/
├── app/
│   ├── app.py                       # Final Streamlit chatbot
│   └── chat_history.json            # Generated locally; do not commit
├── data/
│   ├── raw/
│   └── processed/
│       └── bitext_chat/             # Prepared dataset
├── notebooks/
│   ├── 01_preprocessing.ipynb
│   ├── 02_transformers.ipynb
│   ├── 03_lora.ipynb
│   ├── 04_qlora.ipynb
│   ├── 05_evaluation.ipynb
│   └── 06_vllm.ipynb
├── models/
│   ├── lora/                        # Trained adapter
│   ├── qlora/                       # Trained adapter
│   └── final/                       # Merged model and tokenizer
├── results/
│   ├── lora/
│   ├── qlora/
│   ├── evaluation/full/
│   └── inference/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .dockerignore
├── .gitignore
└── README.md
```

Test-run directories and checkpoints may also exist locally. Large model files and datasets may be kept outside Git, so a fresh clone alone does not necessarily include the trained weights.

## Getting started

### Prerequisites

- Git and Docker Desktop with Docker Compose.
- A local machine with sufficient RAM and disk space for the exported model.
- The trained model directory `models/final/` from the completed experiment.
- A CUDA-enabled GPU only if you intend to repeat training or GPU benchmarks.

FP32 CPU weights alone require roughly 6 GB of RAM; allow extra memory for Docker, tokenization, activations, KV cache and the application. The on-disk 16-bit model is smaller than its FP32 runtime representation.

### 1. Open the project

Use your existing project directory, or clone your own GitHub repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd smart-support-ai
```

Replace the placeholder with the actual repository URL. No public repository address is assumed in this README.

### 2. Restore the trained model

Ensure the following files are present in `models/final/`:

```text
chat_template.jinja
config.json
generation_config.json
model.safetensors
tokenizer.json
tokenizer_config.json
```

If using the project archive created on Vast.ai, extract it from the directory containing the archive:

```bash
tar -xzf smart-support-ai-final.tar.gz
```

No retraining is necessary when the merged model is already available.

### 3. Start the Streamlit service

The Compose service must mount the application and trained model directories. The relevant volume configuration is:

```yaml
services:
  streamlit:
    # Keep the existing build, port and other settings.
    volumes:
      - ./app:/workspace/app
      - ./models:/workspace/models:ro
```

The Streamlit Dockerfile stage must install Streamlit and the CPU inference libraries. The following commands are the relevant additions to the existing stage:

```dockerfile
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir transformers safetensors
```

Use the existing Dockerfile and Compose configuration; the snippets above are not complete replacement files.

```bash
docker compose up -d --build streamlit
docker compose ps
```

Verify the mounted model and dependencies:

```bash
docker compose exec streamlit ls -lh /workspace/models/final
docker compose exec streamlit python -c "import torch, transformers; print('Dependencies OK')"
```

Open **[http://localhost:8501](http://localhost:8501)**. The first model load and CPU generation may take longer than GPU inference.

### 4. Test the chatbot

| Scenario | Example prompt |
| --- | --- |
| Order cancellation | I placed an order yesterday. How can I cancel it? |
| Delivery | My package has not arrived. How can I track it? |
| Refund | I received a damaged product. How can I request a refund? |
| Payment | My payment was declined. What should I do? |
| Account | I forgot my password. How can I reset it? |
| Hallucination check | What is the exact delivery date of my order? |
| Multi-turn context | I received a damaged laptop. / Can I return it? / How long will the refund take? |

These are suggested functional checks, not recorded evaluation scores. The assistant should give guidance rather than claim to know real order details or execute transactions.

### 5. Stop the service

```bash
docker compose stop streamlit
```

## Reproducing the experiments

### Jupyter development environment

```bash
docker compose up -d jupyter
```

Open [http://localhost:8888](http://localhost:8888) and run notebooks in numerical order. Keep Jupyter bound to localhost; a tokenless server should not be exposed publicly.

### GPU training

1. Prepare the dataset using notebook 01 and review the baseline with notebook 02.
2. Set up a CUDA-compatible PyTorch, Transformers, PEFT, TRL and bitsandbytes environment on a GPU instance.
3. Run notebook 03 and notebook 04 in test mode first, then restart the kernel and set `TEST_MODE = False` for the 10-epoch experiments.
4. Adjust the batch configuration to fit the GPU and record the actual settings used.
5. Run notebook 05 in full mode and preserve the metrics and generated predictions.
6. Use notebook 06 to select LoRA, merge its adapter, and export the final model.

The training notebooks require a CUDA GPU as written. Do not run all of notebooks 03–06 on the local CPU just to launch Streamlit; the completed artifacts are sufficient.

### Serve the exported model with vLLM (GPU experiment)

In the original experiment, vLLM was installed in a separate Python environment to avoid changing the training dependencies. With a compatible vLLM installation active and the project root as the working directory, start the server:

```bash
vllm serve models/final \
  --host 127.0.0.1 \
  --port 8000 \
  --served-model-name support-llm \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.5
```

Check the endpoint:

```bash
curl http://127.0.0.1:8000/v1/models
```

Example client request:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="EMPTY"
)

response = client.chat.completions.create(
    model="support-llm",
    messages=[{"role": "user", "content": "How can I track my order?"}],
    temperature=0,
    max_tokens=128
)

print(response.choices[0].message.content)
```

This uses vLLM's OpenAI-compatible protocol, not the hosted OpenAI API. The placeholder key is appropriate only for the local unauthenticated experiment. Do not expose that endpoint publicly without authentication and network controls.

### Preserve and transfer results

Archive the project from its parent directory, excluding the separate vLLM environment and Git metadata:

```bash
tar -czf smart-support-ai-final.tar.gz \
  --exclude='smart-support-ai/.venv-vllm' \
  --exclude='smart-support-ai/.git' \
  --exclude='*/__pycache__' \
  --exclude='*/.ipynb_checkpoints' \
  smart-support-ai
```

Verify local extraction and model files before releasing the GPU instance. Avoid committing large weights directly to GitHub; use an appropriately licensed model repository or external artifact storage if sharing them is required. Add local chat history to `.gitignore` to avoid publishing user conversations:

```gitignore
app/chat_history.json
app/chat_history.tmp
.venv-vllm/
__pycache__/
.ipynb_checkpoints/
```

## Troubleshooting

| Issue | Resolution |
| --- | --- |
| `ModuleNotFoundError: No module named 'torch'` | Install CPU PyTorch in the Streamlit Dockerfile stage and rebuild the service. |
| `/workspace/models/final` does not exist | Restore the local model and add the read-only model volume to Compose. |
| Cannot connect to vLLM | Use the final local Transformers app, or start the vLLM server for the GPU experiment. |
| Model loads slowly or container exits | Check available RAM, Docker memory allocation and container logs. |
| Port already allocated | Stop the conflicting container or change the host port in Compose. |
| Response is slow on CPU | Reduce the response token limit; do not compare CPU latency with the GPU benchmark directly. |

Useful commands:

```bash
docker compose logs -f streamlit
docker stats
docker compose restart streamlit
```

Installing dependencies manually in a running container is temporary. Keep dependencies in the Dockerfile so they survive container recreation.

## Limitations and future work

- **Human evaluation:** complete blinded relevance, accuracy, coherence, quality and hallucination ratings before making strong claims about customer-facing reliability.
- **Synthetic dataset:** reference responses may not reflect a real retailer's policies. Similar paraphrases may occur across splits.
- **No transaction integration:** the model cannot access order databases, payment systems or actual customer accounts; it cannot cancel orders or approve refunds.
- **Context limits:** the training sequence length was 256 tokens, and the UI passes a bounded recent conversation. Long multi-turn behavior has not been formally evaluated.
- **Performance:** the vLLM comparison is based on a small sample; run larger load tests and controlled training comparisons for robust conclusions.
- **Local storage:** JSON conversation history is not encrypted, authenticated or designed for simultaneous independent users.
- **Reproducibility:** preserve final training configuration, package versions, hardware information and artifact checksums for exact reruns.

Potential extensions include retrieval-augmented generation (RAG) over real support policies, secure order-system tools, escalation to human agents, multilingual support, CPU quantization, automated regression tests, authentication, and production monitoring.

## Project status

| Deliverable | Status |
| --- | --- |
| Dataset preparation and train/validation/test split | Completed |
| Transformer baseline experiments | Completed |
| LoRA fine-tuning — 10 epochs | Completed |
| QLoRA fine-tuning — 10 epochs | Completed |
| Automatic evaluation | Completed |
| Human evaluation template | Prepared; ratings pending |
| Final merged LoRA model | Exported |
| GPU vLLM inference and comparison | Completed |
| Local Docker CPU inference | Working; user confirmed |
| Modern Streamlit interface | Implemented |
| Full production deployment | Outside current scope |

## References

- [Bitext customer support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
- [Qwen2.5-1.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [vLLM and PagedAttention paper](https://arxiv.org/abs/2309.06180)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Hugging Face PEFT](https://huggingface.co/docs/peft/)
- [Hugging Face TRL](https://huggingface.co/docs/trl/)
- [vLLM documentation](https://docs.vllm.ai/)
- [Streamlit documentation](https://docs.streamlit.io/)
- [Docker Compose documentation](https://docs.docker.com/compose/)

---

**Smart Support AI | YouCode AI project**

From conversational data preparation to parameter-efficient fine-tuning, model evaluation, optimized inference and a functional local customer support application.

Model and dataset usage remains subject to their respective upstream license terms. No additional project license is asserted here.
