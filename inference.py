"""
inference.py — Baseline agent for the Clinical Triage Environment.

This script connects to the environment, uses an LLM to act as the agent,
runs all 3 tasks, and prints the graded scores.

Required environment variables:
    API_BASE_URL — The LLM API endpoint
    MODEL_NAME — The model identifier
    HF_TOKEN — Hugging Face / API key
"""

import os
import json
import time
from openai import OpenAI

from dotenv import load_dotenv
load_dotenv()

# ---- Configuration ----
API_BASE_URL = os.environ.get("API_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
MODEL_NAME = os.environ.get("MODEL_NAME", "gemini-2.0-flash")
HF_TOKEN = os.environ.get("HF_TOKEN", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
ENV_URL = os.environ.get("ENV_URL", "http://localhost:8000")

# Initialize the OpenAI client
client = OpenAI(
    base_url=API_BASE_URL,
    api_key=GEMINI_API_KEY or HF_TOKEN  # uses Gemini key locally, HF_TOKEN when judges run it
)


def flatten_obs(raw):
    """
    OpenEnv wraps observation in a nested dict like:
    {'observation': {...}, 'reward': 0.0, 'done': False}
    
    Flatten it so we can access obs['response'] directly.
    """
    if 'observation' in raw:
        flat = {**raw['observation']}
        flat['reward'] = raw.get('reward', 0.0)
        flat['done'] = raw.get('done', False)
        return flat
    return raw


# ---- System Prompt for the Agent ----
SYSTEM_PROMPT = """You are a clinical triage AI assistant. You are interviewing a patient to determine 
their diagnosis and appropriate escalation level.

You have the following tools available:
1. ask_question — Ask the patient a question. Parameter: {"question": "your question here"}
2. perform_exam — Perform a physical examination. Parameter: {"exam_type": "e.g., auscultation, blood_pressure"}
3. order_test — Order a diagnostic test. Parameter: {"test_name": "e.g., ECG, troponin, chest_xray, CBC, TSH"}
4. request_history — Request medical history. Parameter: {"category": "e.g., medical_history, family_history, medications"}
5. submit_diagnosis — Submit your final diagnosis. Parameters: {"diagnosis": "your diagnosis", "escalation": "emergency|urgent_referral|routine|watchful_waiting"}

IMPORTANT RULES:
- Be efficient. Ask the minimum questions needed to reach a confident diagnosis.
- Think about what information would MOST change your differential diagnosis.
- When you are confident enough, submit your diagnosis. Don't keep asking if you already know.
- You MUST eventually use submit_diagnosis to end the episode.

Respond with ONLY a JSON object in this exact format (no other text):
{"tool_name": "ask_question", "parameters": {"question": "Does the pain radiate?"}}

or for diagnosis submission:
{"tool_name": "submit_diagnosis", "parameters": {"diagnosis": "STEMI", "escalation": "emergency"}}
"""


def run_episode(task_id: str, env_url: str) -> dict:
    """
    Run one episode of the clinical triage environment.
    """
    import requests
    
    print(f"\n{'='*60}")
    print(f"  TASK: {task_id}")
    print(f"{'='*60}")
    
    # Reset the environment
    reset_response = requests.post(
        f"{env_url}/reset",
        json={"task_id": task_id},
        timeout=30
    )
    
    if reset_response.status_code != 200:
        print(f"  ERROR: Reset failed with status {reset_response.status_code}")
        return {"task_id": task_id, "score": 0.0, "error": "reset_failed"}
    
    obs = flatten_obs(reset_response.json())
    conversation_history = []
    step = 0
    max_steps = obs.get("max_steps", 15)
    
    print(f"  Patient presentation received. Max steps: {max_steps}")
    
    # Add the initial observation to conversation
    conversation_history.append({
        "role": "user",
        "content": f"PATIENT PRESENTATION:\n{obs['response']}\n\nStep {step}/{max_steps}. Choose your next action."
    })
    
    while not obs.get("done", False) and step < max_steps:
        # Get the agent's action from the LLM
        try:
            llm_response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}] + conversation_history,
                temperature=0.1,
                max_tokens=300
            )
            
            agent_text = llm_response.choices[0].message.content.strip()
            
            # Parse the JSON action
            # Handle cases where the LLM wraps it in markdown
            if "```json" in agent_text:
                agent_text = agent_text.split("```json")[1].split("```")[0].strip()
            elif "```" in agent_text:
                agent_text = agent_text.split("```")[1].split("```")[0].strip()
            
            action = json.loads(agent_text)
            
        except (json.JSONDecodeError, Exception) as e:
            print(f"  Step {step}: LLM parse error: {e}")
            action = {
                "tool_name": "submit_diagnosis",
                "parameters": {"diagnosis": "unknown", "escalation": "routine"}
            }
        
        # Send the action to the environment
        # TO THIS:
        step_response = requests.post(
            f"{env_url}/step",
            json={"action": action},
            timeout=30
        )
        
        if step_response.status_code != 200:
            print(f"  Step {step}: Step failed with status {step_response.status_code}")
            break
        
        obs = flatten_obs(step_response.json())
        step += 1
        
        # Log the interaction
        tool = action.get("tool_name", "unknown")
        params = action.get("parameters", {})
        response_text = obs.get('response', 'No response')
        print(f"  Step {step}: [{tool}] {json.dumps(params)[:80]}...")
        print(f"           Response: {response_text[:100]}...")
        
        reward = obs.get("reward", 0)
        if reward != 0:
            print(f"           Reward: {reward}")
        
        # Add to conversation history
        conversation_history.append({
            "role": "assistant",
            "content": json.dumps(action)
        })
        conversation_history.append({
            "role": "user",
            "content": (
                f"RESPONSE: {response_text}\n\n"
                f"Step {step}/{max_steps}. "
                f"{'Choose your next action.' if not obs.get('done') else 'Episode complete.'}"
            )
        })
    
    score = obs.get("score", 0.0)
    if score is None:
        score = 0.0
    
    print(f"\n  FINAL SCORE: {score}")
    print(f"  Steps used: {step}/{max_steps}")
    
    return {
        "task_id": task_id,
        "score": score,
        "steps": step,
        "max_steps": max_steps
    }


def main():
    """Run all tasks and report scores."""
    print("\n" + "="*60)
    print("  CLINICAL TRIAGE RL ENVIRONMENT — BASELINE INFERENCE")
    print("="*60)
    print(f"  API: {API_BASE_URL}")
    print(f"  Model: {MODEL_NAME}")
    print(f"  Environment: {ENV_URL}")
    
    tasks = ["task_easy", "task_medium", "task_hard"]
    results = []
    
    start_time = time.time()
    
    for task_id in tasks:
        result = run_episode(task_id, ENV_URL)
        results.append(result)
    
    elapsed = time.time() - start_time
    
    # Summary
    print("\n" + "="*60)
    print("  SUMMARY")
    print("="*60)
    
    for r in results:
        status = "✓" if r.get("score", 0) >= 0.5 else "✗"
        print(f"  {status} {r['task_id']:15s} → Score: {r.get('score', 0):.3f}  Steps: {r.get('steps', '?')}/{r.get('max_steps', '?')}")
    
    avg_score = sum(r.get("score", 0) for r in results) / len(results)
    print(f"\n  Average Score: {avg_score:.3f}")
    print(f"  Total Time: {elapsed:.1f}s")
    print("="*60)
    
    # Output in machine-readable format
    print("\n--- MACHINE-READABLE OUTPUT ---")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()