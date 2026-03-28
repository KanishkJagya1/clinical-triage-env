"""
matcher.py — Matches agent questions to case responses.

The agent asks questions in natural language. We match them to our
response bank using keyword matching. Simple, fast, deterministic.
"""

# Keyword → response key mapping
# Each entry maps a set of keywords to the response bank key
QUESTION_PATTERNS = {
    # Pain characteristics
    "radiation": ["radiate", "radiating", "spread", "travel", "arm", "jaw", "shoulder", "radiation"],
    "pain_character": ["character", "type of pain", "what does it feel like", "describe the pain", "quality", "nature of pain", "sharp", "dull", "pressure", "crushing"],
    "pain_severity": ["severity", "scale", "1 to 10", "how bad", "how severe", "intensity", "rate the pain", "worst"],
    "pain_onset": ["when did it start", "onset", "how long ago", "when did the pain begin", "started when"],
    "pain_worse": ["worse", "aggravat", "exacerbat", "worsen", "increase"],
    "pain_better": ["better", "relief", "alleviat", "ease", "improve", "help with the pain"],
    
    # Jaw-specific
    "jaw_pain_location": ["where in the jaw", "jaw location", "which side", "location of jaw"],
    "jaw_pain_onset": ["jaw start", "jaw begin", "when did jaw"],
    "jaw_pain_character": ["jaw feel like", "jaw character", "type of jaw"],
    "jaw_trauma": ["jaw injury", "jaw trauma", "hit your jaw", "hurt your jaw"],
    "dental_problems": ["dental", "teeth", "tooth", "dentist"],
    
    # Episode characteristics (for SVT case)
    "episode_duration": ["how long do the episodes last", "how long does it last", "duration", "how many minutes", "how long each"],
    "episode_frequency": ["how often", "frequency", "how many times", "per week", "per month"],
    "episode_onset": ["how do they start", "how does it start", "begin", "onset of episode", "what triggers"],
    "episode_termination": ["how do they stop", "how does it end", "terminate", "resolve", "go away"],
    "episode_triggers": ["trigger", "cause", "bring on", "provoke", "precipitat"],
    "heart_rate_during": ["heart rate during", "how fast", "bpm during", "pulse during"],
    "regularity_during": ["regular or irregular", "rhythm during", "pattern during", "regularity"],
    
    # Associated symptoms
    "sweating": ["sweat", "diaphor", "perspir", "clammy"],
    "nausea": ["nausea", "nauseous", "vomit", "sick to", "queasy"],
    "shortness_of_breath": ["breath", "dyspnea", "breathing", "breathless", "winded", "short of breath"],
    "shortness_of_breath_episodes": ["breath during episode", "breathing during", "dyspnea episode"],
    "dizziness": ["dizzy", "dizziness", "lightheaded", "vertigo", "room spinning"],
    "lightheadedness": ["lightheaded", "faint", "dizzy during"],
    "fainting": ["faint", "syncope", "black out", "pass out", "lost consciousness"],
    "palpitations": ["palpitation", "heart racing", "heart beating fast", "flutter", "skipping"],
    "chest_pain_episodes": ["chest pain during", "chest during episode"],
    "between_episodes": ["between episodes", "in between", "when not having", "normal times"],
    
    # Risk factors
    "smoking": ["smok", "cigarette", "tobacco", "nicotine"],
    "diabetes": ["diabet", "sugar", "glucose", "HbA1c"],
    "hypertension": ["hypertension", "blood pressure history", "high blood pressure", "BP history"],
    "cholesterol": ["cholesterol", "lipid", "statin"],
    "family_history": ["family", "parent", "mother", "father", "genetic", "heredit", "relative"],
    "family_cardiac": ["family cardiac", "family heart", "sudden death in family", "family arrhythmia"],
    "stress": ["stress", "anxi", "worried", "tension", "mental health"],
    "exercise": ["exercise", "physical activity", "workout", "active", "sedentary"],
    "exercise_history": ["exercise routine", "exercise habit", "fitness"],
    
    # Anxiety differentiation (SVT case)
    "anxiety_context": ["anxiety attack", "panic attack", "stress related", "anxiety causing"],
    "anxiety_history": ["history of anxiety", "diagnosed with anxiety", "anxiety disorder", "mental health diagnosis"],
    "panic_symptoms": ["sense of doom", "panic", "fear during", "scared during"],
    
    # Vasovagal differentiation
    "position_change": ["standing up", "position", "postural", "orthostatic", "getting up"],
    "prolonged_standing": ["standing for long", "on your feet", "standing in line"],
    "hot_environments": ["hot", "heat", "crowded", "stuffy"],
    "dehydration": ["hydration", "water intake", "dehydrat", "fluids"],
    
    # WPW/arrhythmia differentiation
    "exercise_relationship": ["during exercise", "while running", "while jogging", "exertion"],
    "exertion": ["exertion", "physical effort", "climbing", "stairs", "walking", "activity related", "exercise related", "worse with activity"],
    "activity_relationship": ["activity", "moving around", "rest vs activity", "worse when moving"],
    "caffeine": ["caffeine", "coffee", "tea", "energy drink"],
    "alcohol": ["alcohol", "drink", "beer", "wine"],
    "drugs": ["drug", "recreational", "cocaine", "amphetamine", "marijuana"],
    "valsalva": ["valsalva", "bear down", "strain", "hold breath", "bearing down", "maneuver"],
    "cold_water": ["cold water", "ice", "cold on face", "dive reflex"],
    
    # Medical history
    "medications": ["medication", "medicine", "pills", "prescription", "drug", "taking anything"],
    "allergies": ["allerg", "reaction to", "sensitive to"],
    "previous_episodes": ["before", "previous", "past episode", "happened before", "earlier", "prior"],
    "previous_cardiac": ["previous heart", "prior cardiac", "heart problem before", "cardiac history"],
    "birth_control": ["birth control", "contracepti", "oral pill", "OCP"],
    "menstrual": ["menstrual", "period", "cycle", "menses"],
    "thyroid": ["thyroid", "TSH", "hyperthyroid", "hypothyroid"],
    "sleep": ["sleep", "insomnia", "rest", "sleeping"],
    "weight_changes": ["weight", "gained", "lost weight", "body weight"],
    "supplements": ["supplement", "vitamin", "pre-workout", "herbal"],
    "recent_illness": ["recent illness", "sick recently", "infection", "flu", "cold"],
    "travel": ["travel", "trip", "abroad", "flying"],
    "recent_meals": ["meal", "food", "ate", "eaten", "spicy"],
    "acid_reflux": ["reflux", "GERD", "heartburn", "acid"],
    "headache": ["headache", "head pain", "migraine"],
    "arm_pain": ["arm pain", "left arm", "arm ache"],
    "back_pain": ["back pain", "back discomfort", "upper back"],
    "fatigue": ["fatigue", "tired", "exhausted", "energy"],
}

# Physical exam name → key mapping
EXAM_PATTERNS = {
    "auscultation": ["auscultation", "listen to heart", "listen to chest", "heart sounds", "lung sounds", "stethoscope"],
    "blood_pressure": ["blood pressure", "BP", "measure BP"],
    "pulse": ["pulse", "radial pulse", "heart rate", "check pulse"],
    "respiratory": ["respiratory", "breathing exam", "lung exam", "chest exam"],
    "abdomen": ["abdomen", "abdominal", "belly", "stomach exam"],
    "peripheral": ["peripheral", "extremities", "legs", "edema", "swelling"],
    "skin": ["skin", "color", "cyanosis", "pallor"],
    "neurological": ["neurological", "neuro", "mental status", "consciousness", "cranial nerve"],
    "thyroid_exam": ["thyroid exam", "neck thyroid", "palpate thyroid"],
    "neck": ["neck", "JVD", "jugular", "carotid"],
    "jaw_exam": ["jaw exam", "TMJ", "mandible", "jaw palpat"],
}

# Test name → key mapping
TEST_PATTERNS = {
    "ECG": ["ECG", "EKG", "electrocardiogram", "12-lead", "heart tracing"],
    "troponin": ["troponin", "cardiac enzyme", "cardiac marker", "trop"],
    "chest_xray": ["chest x-ray", "chest xray", "CXR", "x-ray", "xray"],
    "CBC": ["CBC", "complete blood count", "blood count", "hemoglobin", "WBC"],
    "BMP": ["BMP", "basic metabolic", "electrolytes", "sodium", "potassium", "creatinine", "metabolic panel"],
    "coagulation": ["coagulation", "PT", "INR", "clotting", "bleeding time"],
    "lipid_panel": ["lipid", "cholesterol panel", "lipid panel", "LDL", "HDL"],
    "TSH": ["TSH", "thyroid function", "thyroid test", "thyroid blood"],
    "echocardiogram": ["echocardiogram", "echo", "cardiac ultrasound", "heart ultrasound"],
}

# History request → key mapping
HISTORY_PATTERNS = {
    "medical_history": ["past medical history", "PMH", "medical history", "prior conditions", "previous conditions", "chronic conditions"],
    "surgical_history": ["surgical history", "prior surgery", "operations", "previous surgery"],
    "medications": ["medication list", "current medications", "what medications", "all medications"],
    "allergies": ["allergy list", "all allergies", "drug allergies"],
    "family_history": ["family history", "family medical", "parents health", "hereditary"],
    "social_history": ["social history", "lifestyle", "occupation", "living situation"],
}


def match_question(question: str, case: dict) -> str:
    """
    Match a free-text question to a response from the case.
    
    Strategy: check each keyword pattern against the question (case-insensitive).
    Return the first match found. If no match, return a generic response.
    """
    question_lower = question.lower()
    
    # Try matching against question response patterns
    for key, keywords in QUESTION_PATTERNS.items():
        for keyword in keywords:
            if keyword.lower() in question_lower:
                if key in case.get("responses", {}):
                    return case["responses"][key]
    
    # No match found
    return "The patient says: 'I'm not sure how to answer that. Could you ask me something more specific?'"


def match_exam(exam_type: str, case: dict) -> str:
    """Match a physical exam request to findings from the case."""
    exam_lower = exam_type.lower()
    
    for key, keywords in EXAM_PATTERNS.items():
        for keyword in keywords:
            if keyword.lower() in exam_lower:
                if key in case.get("exam_findings", {}):
                    return case["exam_findings"][key]
    
    return "Physical examination of that area is unremarkable. No abnormal findings."


def match_test(test_name: str, case: dict) -> str:
    """Match a test order to results from the case."""
    test_lower = test_name.lower()
    
    for key, keywords in TEST_PATTERNS.items():
        for keyword in keywords:
            if keyword.lower() in test_lower:
                if key in case.get("test_results", {}):
                    return case["test_results"][key]
    
    return "Test result: Within normal limits. No significant findings."


def match_history(request: str, case: dict) -> str:
    """Match a history request to the case's history."""
    request_lower = request.lower()
    
    for key, keywords in HISTORY_PATTERNS.items():
        for keyword in keywords:
            if keyword.lower() in request_lower:
                if key in case.get("history", {}):
                    return case["history"][key]
    
    return "No additional relevant history to report."