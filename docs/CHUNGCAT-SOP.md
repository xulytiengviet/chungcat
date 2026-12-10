# CHUNGCAT SOP v0.1 - Black-box narrow-domain distillation

Long Ngo | Apache-2.0 (retain upstream attribution). This is an executable
reference scaffold, not a trained model or production certification.

## 0. Scope and rights
Define task, accepted outputs, excluded topics, risk, baseline, latency SLO and
budget. Only use teacher endpoints and source material whose terms permit
training the intended student. Record provider terms/version, dataset license,
approval, model revision, cost ceiling, rate limits and consent. No credential
sharing, scraping, restriction bypass or private customer data. Review licenses
for student and downstream distribution separately.

## 1. Gold before synthesis
Create independent human-authored gold JSONL with id, group, prompt, expected,
kind (in_domain or ood). Group paraphrases and source documents before splitting.
Freeze gold and keep it out of teacher generation, training and hyperparameter
selection. The included nail labels are a deliberately narrow classification
fixture, not a factual booking agent. Real gold needs >=100 cases per stratum
for the default engineering gate, more for statistical power and subgroups.
For free-form answers implement grounded rubric and human blind review instead
of exact-match; do not reuse this label gate blindly.

## 2. Generate with upstream EasyDistill
Install: pip install -e .
Set CHUNGCAT_TEACHER_KEY, CHUNGCAT_TEACHER_URL (explicit authorized endpoint),
CHUNGCAT_TEACHER_MODEL in environment. Inspect all seeds and estimate cost before
running. No network is used by prepare/evaluate. Generation is explicit:
    easydistill --config configs/chungcat/teacher.yaml
The config is intentionally a four-seed smoke example, concurrency 1 and capped
output length. Budget enforcement, retries/cache/resume at scale are not
implemented by the new layer. Stop on errors and reconcile provider usage.
Review generated rows manually; do not copy gold answers into training.
Add group and review fields (approved, training_allowed, reviewer, source).
Save reviewed JSONL in a separate local file. The provided fixture is original
synthetic example data, not actual teacher output or independent evaluation.

## 3. Prepare
    chungcat prepare --source examples/chungcat/reviewed.jsonl --gold examples/chungcat/gold.jsonl --out outputs/chungcat_data
Produces train/dev split by group, LLaMA-Factory dataset registration and
manifest SHA256. Output directory must be new. NFC/casefold/whitespace are used
only for comparison, not to replace original Vietnamese data.
Manual near-duplicate, PII, factuality, distribution and license audit required.

## 4. Train
Use a separate compatible CUDA/PyTorch/LLaMA-Factory environment; pin dependencies
and the base-model revision before a real training run. The sample config is a
starting point, not a verified GPU run.
    llamafactory-cli train configs/chungcat/lora.yaml
Compare unmodified student, teacher if permitted, and adapted student.
Optional QLoRA: set quantization_bit: 4 in training config with compatible BNB
and hardware; measure rather than assume it is faster. Adapter alone requires
the exact base model. Do not use gold for validation loss or tuning.
For ms-swift use upstream docs/training_guide.md and pin its CLI version.

## 5. Evaluate actual served artifacts
Use a compatible local OpenAI-style server for baseline and candidate. Run
the same system prompt, generation settings, hardware and held-out dataset:
    chungcat predict --gold examples/chungcat/gold.jsonl --base-url http://127.0.0.1:8080/v1 --model base --output outputs/base.jsonl --system "Phân loại yêu cầu tiệm nail: DAT_LICH, HOI_GIA, HUY_LICH hoặc NGOAI_PHAM_VI. Chỉ trả về một nhãn."
Repeat on candidate endpoint/model with outputs/candidate.jsonl. No cloud fallback.
    chungcat evaluate --gold examples/chungcat/gold.jsonl --baseline outputs/base.jsonl --candidate outputs/candidate.jsonl --output outputs/eval.json
Exact match after normalization; >=95% in-domain and OOD, no regression against
base on either stratum, >=100 cases per stratum. Exit 2 on gate failure; example
gold is intentionally too small. This does not certify production, safety,
latency or statistical significance. Record p50/p95 latency, RAM/VRAM, human
rubric, teacher agreement, base revision, artifact hashes, runtime version,
and independent adversarial tests before approval. Compare after quantization.

## 6. Export and serve
Merge LoRA with compatible LLaMA-Factory export (base + adapter, template qwen,
finetuning_type lora, export_dir outputs/chungcat_merged), then use llama.cpp
convert_hf_to_gguf.py and llama-quantize for supported model architectures.
Example: llama-quantize model-f16.gguf model-q4.gguf Q4_K_M.
Serve with llama-server -m model-q4.gguf --host 127.0.0.1 --port 8080.
Alternatively vLLM/Ollama where supported; test chat template and stop tokens.
These are documented external operations, not implemented local training/serving
engines. Repeat gold evaluation on the exact deployed quantized artifact.

## 7. Rollout
Shadow mode then limited canary; explicit domain rules and human escalation for
unknowns; never automatically execute bookings or financial actions. Start
offline/local-only, optional approved remote fallback by explicit policy.
Manual release sign-off, version manifest, rollback to prior tested artifact,
monitor error rates and drift. API replacement rate = locally accepted requests /
all requests, measured on representative traffic, not predicted by gold accuracy.

## Roadmap / integration
EasyDistill = existing data engine; LLaMA-Factory / ms-swift = training adapters;
llama.cpp / vLLM = runtime. Mimic-Kit, distilabel, sftmill, DataArc and
local-llm-lora are optional candidates, not vendored or validated integrations.
CVNSS4.0 / Vcorplus / ViOS / B27: optional versioned interfaces after tests;
preserve Unicode, tokenizer, base model weights and round-trip semantics.
Do not claim native ternary inference from 4-bit GGUF.
Upstream references:
- https://github.com/modelscope/easydistill
- https://github.com/hiyouga/LLaMA-Factory
- https://github.com/modelscope/ms-swift
- https://github.com/ggml-org/llama.cpp
- https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html
