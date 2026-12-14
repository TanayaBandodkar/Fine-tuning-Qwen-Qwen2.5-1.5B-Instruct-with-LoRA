# Fine-tuning-Qwen-Qwen2.5-1.5B-Instruct-with-LoRA


## Description
**lora-formatter** fine-tunes a compact, open-source language model (**`Qwen/Qwen2.5-1.5B-Instruct`**) using **LoRA (Low-Rank Adaptation)** on a free **Kaggle Tesla T4 GPU** (14.56 GB VRAM) to reliably transform messy, unstructured support tickets and meeting notes into a strict, machine-readable JSON schema.

Small language models (`1B–1.5B`) are fast and inexpensive to run, but often miss required fields, drift from formatting rules, or misclassify urgency when prompted zero-shot or few-shot. By fine-tuning only `1.18%` of the model's weights (`18.46M` trainable parameters out of `1.56B`), **lora-formatter** achieves `100%` schema and task accuracy on unseen test notes while exposing a unified **LiteLLM** routing interface for seamless switching between a self-hosted LoRA endpoint and hosted APIs.

---
## System Architecture & Workflow

### Technical Architecture Diagram
![Technical Architecture Diagram](images/technical_architecture.jpg)

### Non-Technical Workflow Overview
![Simple Overview Infographic](images/simple_overview.jpg)

## Tech Stack Used
- **Language:** Python 3.11+
- **Base Model:** `Qwen/Qwen2.5-1.5B-Instruct`
- **Fine-Tuning & Training:** Hugging Face `transformers`, `peft` (`LoraConfig`), `trl` (`SFTTrainer` / `SFTConfig`), `accelerate`, PyTorch (`fp16` mixed precision)
- **Data Processing & Evaluation:** `pandas`, Hugging Face `datasets`
- **LLM Gateway:** `LiteLLM` (unified interface for self-hosted OpenAI-compatible endpoints and hosted APIs)
- **Compute Environment:** Kaggle Notebooks (Free Tesla T4 GPU)

---

## Working
1. **Dataset Preparation & Schema Definition:**
   - Built a dataset of **140** noisy support/meeting notes (with casing noise, slang, missing owners, and varied prefixes/suffixes) mapped to a strict 4-key JSON target:
     ```json
     {
       "summary": "string",
       "priority": "low | medium | high",
       "owner": "string",
       "action_items": ["string"]
     }
     ```
   - Split cleanly into **100 train**, **20 validation**, and **20 held-out unseen test** examples.

2. **Baseline Evaluation (Zero-Shot & Few-Shot):**
   - Evaluated the unmodified `Qwen/Qwen2.5-1.5B-Instruct` model on the 20 unseen test examples using both **Zero-Shot** and **2-Shot** prompting to measure baseline JSON validity, schema match, priority accuracy, and latency.

3. **Parameter-Efficient LoRA Fine-Tuning:**
   - Configured an explicit `LoraConfig` (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, targeting attention and MLP projection layers `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
   - Trained for **3 epochs** (`39` update steps, ~`1m 19s` on Tesla T4 using `fp16`), reducing validation loss from `0.8722` to `0.1314` and raising mean token accuracy from `83.22%` to `96.74%`.

4. **Side-by-Side Evaluation & LiteLLM Gateway Routing:**
   - Reloaded the saved LoRA adapter weights onto the base model and evaluated on the same 20 unseen test cases.
   - Integrated a unified **LiteLLM** gateway wrapper so applications can route structured extraction calls to either a served LoRA endpoint or a hosted API provider without changing client code.

---

## Results

Evaluated across **20 unseen test examples** on a Kaggle Tesla T4 GPU:

| Variant | JSON Validity (%) | Schema Match (%) | Priority Acc (%) | Task Score (%) | Avg Latency (s) | Est. Cost / 20 runs |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot Base** | 100.0 | 85.0 | 70.0 | 77.5 | 4.26 | $0.00 (local T4) |
| **Few-Shot Base (2-shot)** | 100.0 | 70.0 | 80.0 | 60.0 | 3.46 | $0.00 (local T4) |
| **LoRA Fine-Tuned** | **100.0** | **100.0** | **100.0** | **100.0** | 5.33 | **$0.00 (local T4)** |

### Key Takeaways
- **100% Schema & Task Reliability:** While Zero-Shot (`77.5%` task score) and 2-Shot (`60.0%` task score) produced syntactically valid JSON, both suffered from missing fields or incorrect priority labels on the `1.5B` base model. LoRA fine-tuning achieved **100.0%** across every metric.
- **Latency & Cost Trade-Off:** Fine-tuned inference averaged `5.33s` per note on T4 (`+1.07s` over zero-shot due to complete, non-truncated field generation) at **$0.00** compute/API cost.
