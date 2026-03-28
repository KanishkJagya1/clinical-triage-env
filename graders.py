"""
graders.py — Standalone grading functions for each task.

Each grader takes the agent's output and returns a score between 0.0 and 1.0.
These are used by the hackathon evaluation system.
"""


def grade_task(agent_output: dict, ground_truth: dict) -> float:
    """
    Universal grading function for all tasks.
    
    Args:
        agent_output: {
            "diagnosis": str,
            "escalation": str,
            "steps": int,
            "questions_asked": list[str]  # matched keys
        }
        ground_truth: {
            "diagnosis": str,
            "escalation": str,
            "max_steps": int,
            "key_question": str
        }
    
    Returns:
        Score between 0.0 and 1.0
    """
    score = 0.0
    
    # 40% — Correct primary diagnosis
    if _diagnosis_match(agent_output.get("diagnosis", ""), ground_truth["diagnosis"]):
        score += 0.40
    
    # 30% — Correct escalation
    if _escalation_match(agent_output.get("escalation", ""), ground_truth["escalation"]):
        score += 0.30
    
    # 20% — Efficiency
    steps_used = agent_output.get("steps", ground_truth["max_steps"])
    efficiency = 1.0 - (steps_used / ground_truth["max_steps"])
    score += 0.20 * max(0.0, efficiency)
    
    # 10% — Key question asked
    questions = agent_output.get("questions_asked", [])
    if ground_truth["key_question"] in questions:
        score += 0.10
    
    return round(score, 3)


def _diagnosis_match(submitted: str, correct: str) -> bool:
    """Check if diagnosis matches (with aliases)."""
    s = submitted.lower().strip()
    c = correct.lower().strip().replace("_", " ")
    
    alias_groups = {
        "stemi": ["stemi", "heart attack", "myocardial infarction", "acute mi", "st elevation"],
        "atypical mi": ["atypical mi", "nstemi", "unstable angina", "acs", "acute coronary syndrome"],
        "svt": ["svt", "supraventricular tachycardia", "paroxysmal svt", "psvt", "avnrt"]
    }
    
    for canonical, aliases in alias_groups.items():
        if c == canonical or c in aliases:
            if s == canonical or s in aliases or any(a in s for a in aliases):
                return True
    return s == c


def _escalation_match(submitted: str, correct: str) -> bool:
    """Check if escalation matches (with aliases)."""
    s = submitted.lower().strip()
    c = correct.lower().strip().replace("_", " ")
    
    alias_groups = {
        "emergency": ["emergency", "emergent", "immediate", "stat", "911"],
        "urgent referral": ["urgent referral", "urgent", "cardiology referral", "referral", "non-urgent referral"],
        "routine": ["routine", "follow up", "outpatient", "scheduled"],
        "watchful waiting": ["watchful waiting", "monitor", "observe", "reassure"]
    }
    
    for canonical, aliases in alias_groups.items():
        if c == canonical or c in aliases:
            if s == canonical or s in aliases or any(a in s for a in aliases):
                return True
    return s == c


# Ground truths for each task (from clinical guidelines)
GROUND_TRUTHS = {
    "task_easy": {
        "diagnosis": "STEMI",
        "escalation": "emergency",
        "key_question": "radiation",
        "max_steps": 10
    },
    "task_medium": {
        "diagnosis": "Atypical_MI",
        "escalation": "emergency",
        "key_question": "exertion",
        "max_steps": 12
    },
    "task_hard": {
        "diagnosis": "SVT",
        "escalation": "urgent_referral",
        "key_question": "episode_duration",
        "max_steps": 15
    }
}