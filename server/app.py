"""
app.py — FastAPI server for the Clinical Triage Environment.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))

from models import TriageAction, TriageObservation
from clinical_triage_environment import ClinicalTriageEnvironment
from openenv.core.env_server import create_fastapi_app

app = create_fastapi_app(ClinicalTriageEnvironment, TriageAction, TriageObservation)