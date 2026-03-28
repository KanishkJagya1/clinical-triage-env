---
title: Clinical Triage RL Environment
emoji: 🏥
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
---


# 🏥 ClinicalTriage-RL: Teaching AI to Think Like a Doctor

## The Problem

India has 1 doctor per 2,100 people. WHO recommends 1 per 1,000. A trained diagnostician takes 7 years to produce. The gap isn't in diagnosis knowledge — LLMs already have that. The gap is in **diagnostic reasoning** — knowing what to ask, when, in what order.

## What This Environment Does

An RL environment where an AI agent learns clinical triage reasoning through sequential interaction with simulated patients. The agent asks questions, performs exams, orders tests, and submits a diagnosis — scored on accuracy, escalation correctness, and efficiency.

## Why This Is RL (Not Just Q&A)

- **Sequential decisions** — each question changes what to ask next
- **Cost per action** — unnecessary questions waste steps
- **Verifiable reward** — ground truth diagnosis exists from clinical guidelines

## Tasks

| Task | Difficulty | Patient | Key Challenge |
|------|-----------|---------|---------------|
| Classic STEMI | Easy | 45M, chest pain | Confirm textbook presentation |
| Atypical MI | Medium | 38F, jaw pain + nausea | Uncover hidden cardiac cause |
| SVT Workup | Hard | 29F, palpitations | Systematic arrhythmia differential |

## Scoring (0.0 - 1.0)

- **40%** — Correct primary diagnosis
- **30%** — Correct escalation decision (emergency / urgent / routine)
- **20%** — Step efficiency (fewer steps = higher score)
- **10%** — Asked the key discriminating question

## Action Space

| Tool | Description | Example |
|------|-------------|---------|
| ask_question | Ask the patient anything | {"question": "Does pain radiate?"} |
| perform_exam | Physical examination | {"exam_type": "auscultation"} |
| order_test | Diagnostic test | {"test_name": "ECG"} |
| request_history | Medical history | {"category": "family_history"} |
| submit_diagnosis | Final answer (ends episode) | {"diagnosis": "STEMI", "escalation": "emergency"} |

## Baseline Results

| Task | Score | Steps Used | Max Steps |
|------|-------|-----------|-----------|
| Easy (STEMI) | 0.940 | 3 | 10 |
| Medium (Atypical MI) | 0.900 | 6 | 12 |
| Hard (SVT) | 0.780 | 9 | 15 |
| **Average** | **0.873** | | |

## Quick Start
```bash
pip install openenv-core fastapi uvicorn pydantic openai

# Run locally
uvicorn server.app:app --host 0.0.0.0 --port 8000

# Run inference
export API_BASE_URL="your-llm-endpoint"
export MODEL_NAME="your-model"
export HF_TOKEN="your-key"
export ENV_URL="http://localhost:8000"
python inference.py
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| API_BASE_URL | LLM API endpoint |
| MODEL_NAME | Model identifier |
| HF_TOKEN | API key for LLM calls |
| ENV_URL | Environment URL (localhost or HF Space) |

## The Bigger Picture

The trained agent becomes the reasoning engine inside telemedicine platforms, insurance validators, diagnostic labs, and rural health workers' smartphones. The environment is not the product — it's the **factory**. The trained agent is what comes out.