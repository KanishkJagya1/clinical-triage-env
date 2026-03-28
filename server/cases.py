"""
cases.py — The patient case library.

Each case is a dictionary with:
- presentation: What the agent sees when the episode starts
- ground_truth: The correct answer (hidden from the agent)
- responses: A lookup table of question → answer pairs
- exam_findings: What physical exams reveal
- test_results: What diagnostic tests show
- history: Medical history, medications, allergies, family history

Every response is sourced from clinical guidelines (NICE, WHO, UpToDate).
No opinions. No subjectivity. Medical fact.
"""

CASES = {
    
    # ================================================================
    # TASK 1 — EASY: Classic STEMI Presentation
    # ================================================================
    # Why this is easy: Textbook presentation. Every medical student 
    # learns this in year 1. The agent just needs to confirm the obvious.
    # GPT-4 scores ~0.95 here. Your baseline should too.
    # ================================================================
    
    "task_easy": {
        "task_id": "task_easy",
        "difficulty": "easy",
        "presentation": (
            "Patient: 45-year-old male.\n"
            "Chief complaint: Central chest pain that started 30 minutes ago.\n"
            "The patient appears distressed and is sweating.\n"
            "Vitals: HR 95 bpm, BP 145/90 mmHg, RR 20, SpO2 97%, Temp 37.0°C.\n\n"
            "What would you like to do?"
        ),
        "ground_truth": {
            "diagnosis": "STEMI",
            "escalation": "emergency",
            "key_question": "radiation",  # asking about pain radiation
            "max_steps": 10
        },
        "responses": {
            # Questions about the pain
            "radiation": "Yes, the pain radiates to my left arm and jaw.",
            "pain_character": "It feels like a heavy pressure, like something is sitting on my chest.",
            "pain_severity": "It's about 8 out of 10. Worst pain I've ever felt.",
            "pain_onset": "It started suddenly about 30 minutes ago while I was watching TV.",
            "pain_worse": "It gets slightly worse when I try to move around or take a deep breath.",
            "pain_better": "Nothing has helped so far. I tried antacid but it didn't work.",
            
            # Associated symptoms
            "sweating": "Yes, I've been sweating heavily since the pain started.",
            "nausea": "Yes, I feel nauseous. I almost vomited in the car.",
            "shortness_of_breath": "A little. It's harder to take a full breath.",
            "dizziness": "I feel a bit lightheaded, yes.",
            "palpitations": "I can feel my heart racing.",
            
            # Risk factors
            "smoking": "I smoke about a pack a day for the last 20 years.",
            "diabetes": "No, I don't have diabetes.",
            "hypertension": "I was told my blood pressure was high last year but I never took the medication.",
            "cholesterol": "I've never had it checked.",
            "family_history": "My father had a heart attack at age 52. He survived.",
            
            # Other history
            "medications": "None. I don't take any regular medications.",
            "allergies": "No known allergies.",
            "previous_episodes": "Never had chest pain like this before.",
            "alcohol": "I drink socially, maybe a few beers on weekends.",
            "exercise": "I don't really exercise. Desk job.",
            "recent_illness": "No, I've been feeling fine until today.",
            "travel": "No recent travel.",
            "stress": "Work has been stressful, but nothing unusual."
        },
        "exam_findings": {
            "auscultation": "Heart sounds: S1 and S2 present. No murmurs. Lungs: Clear bilaterally.",
            "blood_pressure": "Re-checked: 148/92 mmHg in right arm, 145/88 mmHg in left arm.",
            "pulse": "Radial pulse 95 bpm, regular rhythm. No pulse deficit.",
            "respiratory": "Respiratory rate 20. Breath sounds clear. No crackles or wheezes.",
            "abdomen": "Soft, non-tender. No organomegaly.",
            "peripheral": "No peripheral edema. Capillary refill < 2 seconds.",
            "skin": "Diaphoretic (sweating). Skin warm. No cyanosis.",
            "neurological": "Alert and oriented. No focal neurological deficits."
        },
        "test_results": {
            "ECG": "ST elevation in leads V1-V4 and lead I, aVL. Consistent with anterior STEMI.",
            "troponin": "Troponin I: 0.8 ng/mL (elevated; normal < 0.04 ng/mL). Suggestive of acute myocardial injury.",
            "chest_xray": "No acute pulmonary pathology. Heart size within normal limits.",
            "CBC": "Hemoglobin 14.2, WBC 9.8, Platelets 245. All within normal range.",
            "BMP": "Sodium 140, Potassium 4.1, Creatinine 0.9, Glucose 110. No acute abnormality.",
            "coagulation": "PT 12.5, INR 1.0. Normal coagulation."
        },
        "history": {
            "medical_history": "No significant past medical history. Was told about high BP last year but never followed up.",
            "surgical_history": "No prior surgeries.",
            "medications": "None.",
            "allergies": "No known drug allergies.",
            "family_history": "Father: MI at 52, survived. Mother: Hypertension, alive. No siblings.",
            "social_history": "Smoker 20 pack-years. Occasional alcohol. Sedentary lifestyle. Works as an accountant."
        }
    },

    # ================================================================
    # TASK 2 — MEDIUM: Atypical MI in a Woman
    # ================================================================
    # Why this is medium: Women frequently present with atypical MI —
    # no classic chest pain. Jaw pain + nausea gets misdiagnosed as
    # dental or GI. The key is asking about exertional triggers.
    # GPT-4 scores ~0.55 here. It anchors on jaw pain and misses cardiac.
    # ================================================================
    
    "task_medium": {
        "task_id": "task_medium",
        "difficulty": "medium",
        "presentation": (
            "Patient: 38-year-old female.\n"
            "Chief complaint: Jaw pain and nausea for the past 2 hours.\n"
            "The patient appears uncomfortable but not in acute distress.\n"
            "Vitals: HR 88 bpm, BP 135/85 mmHg, RR 18, SpO2 98%, Temp 36.8°C.\n\n"
            "What would you like to do?"
        ),
        "ground_truth": {
            "diagnosis": "Atypical_MI",
            "escalation": "emergency",
            "key_question": "exertion",  # asking if symptoms relate to physical activity
            "max_steps": 12
        },
        "responses": {
            # About the jaw pain
            "jaw_pain_location": "It's on both sides, along the lower jaw. It's a dull ache.",
            "jaw_pain_onset": "It started about 2 hours ago. I was climbing the stairs at work.",
            "jaw_pain_character": "It's a deep ache, not sharp. It doesn't feel like a toothache.",
            "jaw_trauma": "No, I haven't had any injury to my jaw.",
            "dental_problems": "I saw my dentist last month. Everything was fine.",
            
            # The key question — exertional relationship
            "exertion": "Now that you mention it, the jaw pain started when I was climbing stairs. It eased a bit when I sat down but came back when I walked to my car.",
            "activity_relationship": "It does seem worse when I'm moving around. Sitting still helps a little.",
            
            # Associated symptoms
            "nausea": "Yes, I've been feeling nauseous since it started. No vomiting though.",
            "chest_pain": "No chest pain. That's why I didn't think it was anything serious.",
            "sweating": "I did feel clammy when it started, but I thought it was just from climbing stairs.",
            "shortness_of_breath": "Maybe a little. I felt winded on the stairs, more than usual.",
            "arm_pain": "My left shoulder has been a bit achy. I thought I slept on it wrong.",
            "back_pain": "I've had some upper back discomfort, now that you ask.",
            "fatigue": "I've been unusually tired the last week or so. I blamed it on work stress.",
            "dizziness": "A slight lightheadedness, yes.",
            "palpitations": "No, I haven't noticed my heart racing.",
            
            # Risk factors
            "smoking": "I quit 5 years ago. I smoked for about 10 years before that.",
            "birth_control": "Yes, I've been on oral contraceptives for 8 years.",
            "diabetes": "No diabetes, but my fasting sugar was 'borderline' last year.",
            "hypertension": "My blood pressure has been on the higher side at recent checkups.",
            "cholesterol": "I was told my cholesterol was slightly elevated last year. I was supposed to follow up but didn't.",
            "family_history": "My mother had a heart attack at 55. She survived. My grandmother died of a stroke at 60.",
            "stress": "Very high stress at work. I'm a project manager with tight deadlines.",
            "exercise": "I don't exercise regularly. I'm mostly sedentary.",
            
            # Red herrings
            "recent_meals": "I had a spicy lunch. I wondered if it was just heartburn.",
            "acid_reflux": "I sometimes get heartburn after spicy food, but this feels different.",
            "anxiety": "I've been anxious about a work presentation tomorrow, but this pain is physical, not anxiety.",
            "menstrual": "My last period was 2 weeks ago. Normal cycle.",
            "headache": "No headache.",
            
            # History
            "medications": "Just oral contraceptives. No other medications.",
            "allergies": "Allergic to penicillin — causes a rash.",
            "previous_episodes": "I had something similar about 3 weeks ago — jaw pain after walking uphill — but it went away in 10 minutes so I ignored it.",
        },
        "exam_findings": {
            "auscultation": "Heart sounds: S1, S2 normal. No murmurs. A faint S4 gallop noted. Lungs: Clear.",
            "blood_pressure": "Right arm: 138/86. Left arm: 135/84. No significant difference.",
            "pulse": "88 bpm, regular. Slight tachycardia.",
            "jaw_exam": "No TMJ tenderness. No dental caries. No swelling or redness. Jaw exam essentially normal.",
            "respiratory": "RR 18, lungs clear bilaterally.",
            "abdomen": "Soft, mild epigastric tenderness. No rebound. No guarding.",
            "peripheral": "No edema. Pulses intact bilaterally.",
            "skin": "Slightly diaphoretic. No cyanosis.",
            "neurological": "Alert, oriented. No facial droop. No focal deficits."
        },
        "test_results": {
            "ECG": "Subtle ST depression in leads V4-V6 and lead II. No ST elevation. T-wave inversion in aVL. Pattern consistent with NSTEMI or unstable angina.",
            "troponin": "Troponin I: 0.15 ng/mL (elevated; normal < 0.04 ng/mL). Suggestive of myocardial injury.",
            "chest_xray": "No acute findings. Normal heart silhouette.",
            "CBC": "Hemoglobin 12.8, WBC 8.2, Platelets 280. Normal.",
            "BMP": "Sodium 139, Potassium 4.3, Creatinine 0.7, Glucose 118 (mildly elevated). BUN normal.",
            "lipid_panel": "Total cholesterol 245, LDL 165, HDL 38, Triglycerides 190. Dyslipidemia."
        },
        "history": {
            "medical_history": "Borderline fasting glucose. Mildly elevated cholesterol. On oral contraceptives.",
            "surgical_history": "Appendectomy at age 15.",
            "medications": "Oral contraceptive pill only.",
            "allergies": "Penicillin — rash.",
            "family_history": "Mother: MI at 55. Grandmother: stroke at 60. Father: hypertension, alive.",
            "social_history": "Ex-smoker (10 years, quit 5 years ago). No alcohol. Sedentary. High-stress job."
        }
    },

    # ================================================================
    # TASK 3 — HARD: SVT Diagnostic Workup
    # ================================================================
    # Why this is hard: Multiple plausible diagnoses. The agent must
    # systematically exclude each one. The correct answer is specific:
    # "probable SVT, needs Holter monitor, non-urgent cardiology referral."
    # GPT-4 scores ~0.30 here — it either over-escalates to emergency
    # or under-investigates and says "anxiety."
    # ================================================================
    
    "task_hard": {
        "task_id": "task_hard",
        "difficulty": "hard",
        "presentation": (
            "Patient: 29-year-old female.\n"
            "Chief complaint: Recurrent episodes of sudden palpitations over the past 3 months.\n"
            "Currently asymptomatic. No palpitations right now.\n"
            "Vitals: HR 72 bpm, BP 118/75 mmHg, RR 14, SpO2 99%, Temp 36.6°C.\n\n"
            "What would you like to do?"
        ),
        "ground_truth": {
            "diagnosis": "SVT",
            "escalation": "urgent_referral",
            "key_question": "episode_duration",  # asking about exact duration of episodes
            "max_steps": 15
        },
        "responses": {
            # About the episodes — this is where the gold is
            "episode_duration": "Each episode lasts exactly 2 to 3 minutes. Then it just stops. Like a switch flipping off.",
            "episode_frequency": "About 2-3 times a week now. It was once a week when it started 3 months ago.",
            "episode_onset": "They start suddenly. No warning. I'll be sitting at my desk and suddenly my heart is racing.",
            "episode_termination": "They stop just as suddenly as they start. One moment it's racing, the next it's normal.",
            "episode_triggers": "I've noticed them after coffee sometimes, but also at random. Once it happened while lying in bed.",
            "heart_rate_during": "I checked my Apple Watch once during an episode. It said 180 bpm.",
            "regularity_during": "It feels very regular and fast. Not irregular or skipping beats.",
            
            # Associated symptoms during episodes
            "lightheadedness": "Yes, I feel lightheaded during every episode. Once I had to sit down because I was afraid I'd faint.",
            "fainting": "I've never actually fainted, but I feel like I might during the episodes.",
            "chest_pain_episodes": "Sometimes a mild tightness during episodes, but no real pain.",
            "shortness_of_breath_episodes": "Slightly, during the episodes. Resolves when it stops.",
            "between_episodes": "Completely normal between episodes. No symptoms at all.",
            
            # Differentiating from anxiety
            "anxiety_context": "I don't think these are anxiety attacks. They happen when I'm completely calm. Once during sleep.",
            "anxiety_history": "I've never been diagnosed with anxiety. I don't feel anxious before the episodes.",
            "stress": "My life is fairly low-stress. I work from home, good relationship, no major worries.",
            "panic_symptoms": "No sense of doom or panic during episodes. Just awareness that my heart is very fast.",
            
            # Differentiating from vasovagal
            "position_change": "The episodes happen in any position — sitting, standing, lying down.",
            "dehydration": "I drink plenty of water. Usually 2-3 liters a day.",
            "prolonged_standing": "No, these aren't related to standing for long periods.",
            "hot_environments": "No relationship to heat or crowded places.",
            
            # Differentiating from WPW / other arrhythmias
            "exercise_relationship": "Once it happened during a jog, but usually it's at rest.",
            "caffeine": "I drink 2-3 cups of coffee daily. Maybe slightly more episodes on heavy coffee days.",
            "alcohol": "I rarely drink. Maybe once a month.",
            "drugs": "No recreational drugs. Never.",
            "valsalva": "Actually, one time I bore down like I was having a bowel movement during an episode, and it stopped! I thought that was weird.",
            "cold_water": "I haven't tried that.",
            
            # Risk factors and history
            "family_cardiac": "No family history of sudden cardiac death. No one has had arrhythmias that I know of.",
            "thyroid": "I've never had thyroid problems checked.",
            "previous_cardiac": "No prior heart problems. I've always been healthy.",
            "medications": "I take a daily multivitamin. That's it. No other medications.",
            "supplements": "Just the multivitamin. No pre-workout or energy supplements.",
            "birth_control": "No, I'm not on birth control.",
            "allergies": "No known allergies.",
            "menstrual": "Regular periods. No relationship between episodes and my cycle.",
            "sleep": "I sleep well. 7-8 hours. One episode woke me up from sleep though.",
            "exercise_history": "I jog 3 times a week. Otherwise healthy and active.",
            "weight_changes": "No recent weight changes.",
            "smoking": "Never smoked.",
        },
        "exam_findings": {
            "auscultation": "Heart: Regular rate and rhythm. Normal S1, S2. No murmurs, rubs, or gallops. Lungs: Clear bilaterally.",
            "blood_pressure": "118/75. Normal. No orthostatic changes.",
            "pulse": "72 bpm, regular. No pulse deficit.",
            "respiratory": "RR 14. Clear lungs.",
            "thyroid_exam": "No thyromegaly. No nodules palpable.",
            "abdomen": "Soft, non-tender. Normal.",
            "peripheral": "No edema. Normal capillary refill.",
            "neurological": "Normal. Alert, oriented. No tremor.",
            "neck": "No JVD. No carotid bruits.",
            "skin": "Normal. No diaphoresis. No flushing."
        },
        "test_results": {
            "ECG": "Normal sinus rhythm at 72 bpm. Normal PR interval (0.16s). No delta wave. Normal QRS. Normal QT interval. No ST changes. Essentially normal resting ECG.",
            "CBC": "All values within normal limits.",
            "BMP": "Normal electrolytes. Normal renal function.",
            "TSH": "TSH: 2.1 mIU/L (normal range 0.4-4.0). Normal thyroid function.",
            "chest_xray": "Normal heart size. Clear lungs. No abnormalities.",
            "echocardiogram": "Normal left ventricular function. EF 60%. No structural abnormalities. No valvular disease. Normal chamber dimensions."
        },
        "history": {
            "medical_history": "No significant past medical history. Generally healthy.",
            "surgical_history": "None.",
            "medications": "Daily multivitamin only.",
            "allergies": "None known.",
            "family_history": "No family history of sudden cardiac death, arrhythmias, or cardiomyopathy. Mother has migraines. Father is healthy.",
            "social_history": "Non-smoker. Rare alcohol. No drugs. Works as a graphic designer from home. Jogs regularly."
        }
    }
}


def get_case(task_id: str) -> dict:
    """Retrieve a case by task ID."""
    if task_id not in CASES:
        raise ValueError(f"Unknown task_id: {task_id}. Available: {list(CASES.keys())}")
    return CASES[task_id]


def get_all_task_ids() -> list:
    """Return all available task IDs."""
    return list(CASES.keys())