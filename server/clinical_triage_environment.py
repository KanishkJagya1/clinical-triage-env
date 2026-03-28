"""
clinical_triage_environment.py — The core environment.

This simulates a clinical triage interaction where an AI agent
interviews a simulated patient, performs examinations, orders tests,
and submits a diagnosis. The agent is scored on diagnostic accuracy,
escalation correctness, and efficiency.

Why this is RL:
- Sequential decisions (each question changes what to ask next)
- Cost per action (unnecessary questions waste steps)
- Verifiable reward (ground truth diagnosis exists)

NOTE: OpenEnv passes the class (not an instance) to create_fastapi_app.
It creates a NEW instance for each request. So we store all episode state
in a class-level dict (_shared) that persists across instances.
"""

import uuid
from typing import Optional

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from cases import get_case, get_all_task_ids
from matcher import match_question, match_exam, match_test, match_history, QUESTION_PATTERNS
from models import TriageAction, TriageObservation

# Questions that are always "relevant" regardless of case
ALWAYS_RELEVANT = {
    "medications", "allergies", "family_history", "previous_episodes",
    "smoking", "hypertension", "diabetes"
}

# Case-specific key discriminating questions
RELEVANT_QUESTIONS = {
    "task_easy": {
        "radiation", "pain_character", "pain_onset", "sweating", "nausea",
        "smoking", "family_history", "hypertension"
    },
    "task_medium": {
        "exertion", "activity_relationship", "jaw_pain_onset", "sweating",
        "arm_pain", "fatigue", "previous_episodes", "birth_control",
        "family_history", "cholesterol"
    },
    "task_hard": {
        "episode_duration", "episode_termination", "episode_frequency",
        "heart_rate_during", "regularity_during", "valsalva",
        "anxiety_context", "position_change", "caffeine",
        "between_episodes", "exercise_relationship"
    }
}


class ClinicalTriageEnvironment(Environment):
    """
    RL environment for clinical triage reasoning.
    """

    # ---- Class-level shared state ----
    # OpenEnv creates a new instance per request, so instance variables
    # don't persist between reset() and step(). This dict does.
    _shared = {
        "case": None,
        "task_id": None,
        "episode_id": "",
        "questions_asked": [],
        "exams_done": [],
        "tests_ordered": [],
        "matched_keys": set(),
        "total_reward": 0.0,
        "done": False,
        "final_score": None,
        "step_count": 0
    }

    def __init__(self):
        s = ClinicalTriageEnvironment._shared
        self._state = State(
            episode_id=s.get("episode_id", ""),
            step_count=s.get("step_count", 0)
        )

    def reset(self, task_id: str = "task_easy") -> TriageObservation:
        """Start a new episode with the specified case."""
        case = get_case(task_id)
        episode_id = str(uuid.uuid4())

        # Reset all shared state
        ClinicalTriageEnvironment._shared = {
            "case": case,
            "task_id": task_id,
            "episode_id": episode_id,
            "questions_asked": [],
            "exams_done": [],
            "tests_ordered": [],
            "matched_keys": set(),
            "total_reward": 0.0,
            "done": False,
            "final_score": None,
            "step_count": 0
        }

        self._state = State(episode_id=episode_id, step_count=0)

        return TriageObservation(
            response=case["presentation"],
            step_number=0,
            max_steps=case["ground_truth"]["max_steps"],
            done=False,
            reward=0.0,
            task_id=task_id,
            available_tools=[
                "ask_question", "perform_exam", "order_test",
                "request_history", "submit_diagnosis"
            ]
        )

    def step(self, action: TriageAction) -> TriageObservation:
        """Process one agent action and return the result."""
        s = ClinicalTriageEnvironment._shared
        case = s["case"]

        # Safety check — if case is None, reset was never called
        if case is None:
            return TriageObservation(
                response="Error: No active episode. Call reset() first.",
                step_number=0,
                max_steps=10,
                done=True,
                reward=0.0,
                task_id=""
            )

        # If episode already ended
        if s["done"]:
            return TriageObservation(
                response="This episode has already ended. Call reset() to start a new one.",
                step_number=s["step_count"],
                max_steps=case["ground_truth"]["max_steps"],
                done=True,
                reward=0.0,
                score=s["final_score"],
                task_id=s["task_id"]
            )

        s["step_count"] += 1
        self._state = State(episode_id=s["episode_id"], step_count=s["step_count"])
        step_reward = 0.0
        response = ""

        # ---- Handle each tool ----

        if action.tool_name == "ask_question":
            question = action.parameters.get("question", "")
            s["questions_asked"].append(question)
            response = match_question(question, case)

            matched_key = self._find_matched_key(question, case)
            if matched_key:
                relevant_set = RELEVANT_QUESTIONS.get(s["task_id"], set()) | ALWAYS_RELEVANT
                if matched_key in relevant_set and matched_key not in s["matched_keys"]:
                    step_reward = 0.05
                    s["matched_keys"].add(matched_key)
                elif matched_key in s["matched_keys"]:
                    step_reward = -0.03
                else:
                    step_reward = -0.01
            else:
                step_reward = -0.02

        elif action.tool_name == "perform_exam":
            exam_type = action.parameters.get("exam_type", "")
            s["exams_done"].append(exam_type)
            response = match_exam(exam_type, case)
            step_reward = 0.02

        elif action.tool_name == "order_test":
            test_name = action.parameters.get("test_name", "")
            s["tests_ordered"].append(test_name)
            response = match_test(test_name, case)
            step_reward = 0.01

        elif action.tool_name == "request_history":
            request = action.parameters.get("category", "")
            response = match_history(request, case)
            step_reward = 0.02

        elif action.tool_name == "submit_diagnosis":
            diagnosis = action.parameters.get("diagnosis", "")
            escalation = action.parameters.get("escalation", "")

            s["final_score"] = self._grade(diagnosis, escalation, case, s)
            step_reward = s["final_score"]
            s["done"] = True

            response = (
                f"Diagnosis submitted.\n"
                f"Your diagnosis: {diagnosis}\n"
                f"Your escalation: {escalation}\n"
                f"Score: {s['final_score']:.3f}\n"
                f"Episode complete."
            )

        else:
            response = (
                f"Unknown tool: '{action.tool_name}'. "
                f"Available tools: ask_question, perform_exam, order_test, "
                f"request_history, submit_diagnosis"
            )
            step_reward = -0.05

        # Check if max steps reached
        if not s["done"] and s["step_count"] >= case["ground_truth"]["max_steps"]:
            s["done"] = True
            s["final_score"] = 0.0
            response += "\nMax steps reached. Episode ended without a diagnosis. Score: 0.0"

        s["total_reward"] += step_reward

        return TriageObservation(
            response=response,
            step_number=s["step_count"],
            max_steps=case["ground_truth"]["max_steps"],
            done=s["done"],
            reward=step_reward,
            score=s["final_score"] if s["done"] else None,
            task_id=s["task_id"],
            available_tools=[
                "ask_question", "perform_exam", "order_test",
                "request_history", "submit_diagnosis"
            ] if not s["done"] else []
        )

    @property
    def state(self) -> State:
        """Return current episode state."""
        return self._state

    def _find_matched_key(self, question: str, case: dict) -> Optional[str]:
        """Find which response key a question matched to."""
        question_lower = question.lower()
        for key, keywords in QUESTION_PATTERNS.items():
            for keyword in keywords:
                if keyword.lower() in question_lower:
                    if key in case.get("responses", {}):
                        return key
        return None

    def _grade(self, diagnosis: str, escalation: str, case: dict, s: dict) -> float:
        """
        Grade the agent's final submission.

        Scoring:
        - 40% correct diagnosis category
        - 30% correct escalation decision
        - 20% efficiency (steps used vs max)
        - 10% asked the key discriminating question
        """
        gt = case["ground_truth"]
        score = 0.0

        if self._diagnosis_matches(diagnosis, gt["diagnosis"]):
            score += 0.40

        if self._escalation_matches(escalation, gt["escalation"]):
            score += 0.30

        efficiency = 1.0 - (s["step_count"] / gt["max_steps"])
        score += 0.20 * max(0.0, efficiency)

        if gt["key_question"] in s["matched_keys"]:
            score += 0.10

        return round(score, 3)

    def _diagnosis_matches(self, submitted: str, correct: str) -> bool:
        """Fuzzy match for diagnosis."""
        submitted_lower = submitted.lower().strip()
        correct_lower = correct.lower().strip()

        if submitted_lower == correct_lower:
            return True

        aliases = {
            "stemi": ["stemi", "st elevation mi", "st-elevation myocardial infarction",
                       "heart attack", "myocardial infarction", "acute mi", "anterior stemi",
                       "st elevation myocardial infarction"],
            "atypical_mi": ["atypical mi", "atypical myocardial infarction", "nstemi",
                            "non-st elevation mi", "unstable angina", "acs",
                            "acute coronary syndrome", "atypical heart attack",
                            "non-st elevation myocardial infarction"],
            "svt": ["svt", "supraventricular tachycardia", "paroxysmal svt", "psvt",
                     "paroxysmal supraventricular tachycardia", "avnrt", "avrt",
                     "atrioventricular nodal reentrant tachycardia"]
        }

        for key, alias_list in aliases.items():
            if correct_lower.replace("_", " ") == key.replace("_", " ") or correct_lower == key:
                if submitted_lower in alias_list or any(a in submitted_lower for a in alias_list):
                    return True

        return False

    def _escalation_matches(self, submitted: str, correct: str) -> bool:
        """Fuzzy match for escalation level."""
        submitted_lower = submitted.lower().strip()
        correct_lower = correct.lower().strip()

        if submitted_lower == correct_lower:
            return True

        aliases = {
            "emergency": ["emergency", "emergent", "immediate", "stat", "call 911",
                          "activate cath lab", "code stemi", "emergency department"],
            "urgent_referral": ["urgent referral", "urgent", "soon", "within days",
                                "cardiology referral", "urgent cardiology", "refer urgently",
                                "non-urgent referral", "referral"],
            "routine": ["routine", "follow up", "follow-up", "scheduled", "outpatient"],
            "watchful_waiting": ["watchful waiting", "monitor", "observe", "reassure",
                                  "no immediate action"]
        }

        for key, alias_list in aliases.items():
            if correct_lower.replace("_", " ") == key.replace("_", " ") or correct_lower == key:
                if submitted_lower in alias_list or any(a in submitted_lower for a in alias_list):
                    return True

        return False