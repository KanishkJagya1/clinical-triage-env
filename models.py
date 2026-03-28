"""
models.py — The language of our clinical triage environment.

Every interaction between agent and environment uses these types.
The agent sends an Action. The environment responds with an Observation.
The system tracks State internally.
"""

from typing import List, Optional, Dict, Any
from pydantic import Field
from openenv.core.env_server.types import Action, Observation


class TriageAction(Action):
    """
    What the agent can do at each step.
    
    Available tools:
    - "ask_question": Ask the patient something (free text)
    - "perform_exam": Do a physical examination (e.g., "auscultation", "blood_pressure")
    - "order_test": Order a diagnostic test (e.g., "ECG", "troponin", "chest_xray")
    - "request_history": Ask about medical history, medications, allergies, family history
    - "submit_diagnosis": Submit final diagnosis and escalation level (ends episode)
    """
    tool_name: str = Field(
        ..., 
        description="One of: ask_question, perform_exam, order_test, request_history, submit_diagnosis"
    )
    parameters: Dict[str, Any] = Field(
        default_factory=dict,
        description="Parameters for the tool. E.g., {'question': 'Does the pain radiate?'} or {'diagnosis': 'STEMI', 'escalation': 'emergency'}"
    )


class TriageObservation(Observation):
    """
    What the agent sees after taking an action.
    """
    response: str = Field(
        ..., 
        description="The patient's response, exam finding, or test result"
    )
    step_number: int = Field(
        ..., 
        description="Current step in this episode (starts at 1)"
    )
    max_steps: int = Field(
        ..., 
        description="Maximum steps allowed for this case"
    )
    done: bool = Field(
        default=False, 
        description="True when episode is over (diagnosis submitted or max steps reached)"
    )
    reward: float = Field(
        default=0.0, 
        description="Reward for this step"
    )
    available_tools: List[str] = Field(
        default_factory=lambda: [
            "ask_question", "perform_exam", "order_test", 
            "request_history", "submit_diagnosis"
        ],
        description="Tools the agent can use"
    )
    score: Optional[float] = Field(
        default=None, 
        description="Final graded score (0.0-1.0), only present when done=True"
    )
    task_id: str = Field(
        default="", 
        description="Which task/case is active"
    )