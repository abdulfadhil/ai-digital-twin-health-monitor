
APP_NAME    = "AI-Driven Digital Twin Health Monitor"
APP_VERSION = "1.0.0"
PATIENT_ID_PREFIX = "DT"

OUTPUT_DIR        = "output_charts"
MODELS_DIR        = "models/saved"
DATA_DIR          = "data"
RAW_DATA_DIR      = "data/raw"
PROCESSED_DIR     = "data/processed"
UNIFIED_DATASET   = "data/processed/unified_dataset.csv"

NORMAL_RANGES = {
    "age":               (0,   120),
    "gender":            (0,     1),
    "blood_pressure":    (70,  180),
    "cholesterol":       (100, 300),
    "blood_sugar":       (60,  400),
    "bmi":               (10,   60),
    "heart_rate":        (40,  200),
    "smoking":           (0,     1),
    "exercise_hours":    (0,    20),
    "alcohol_units":     (0,    30),
    "stress_level":      (1,    10),
    "sleep_hours":       (3,    12),
    "family_history":    (0,     1),
    "chest_pain":        (0,     1),
    "shortness_breath":  (0,     1),
    "fatigue":           (0,     1),
    "creatinine":        (0.5,  10),
    "hba1c":             (4.0,  14),
}

RISK_THRESHOLDS = {
    "low":      0.30,
    "moderate": 0.60,
    "high":     0.80,
}

RISK_LABELS = {
    "low":      "LOW",
    "moderate": "MODERATE",
    "high":     "HIGH",
    "critical": "CRITICAL",
}

RISK_COLORS = {
    "LOW":      "green",
    "MODERATE": "yellow",
    "HIGH":     "orange",
    "CRITICAL": "red",
}

HEALTH_SCORE_WEIGHTS = {
    "blood_pressure":  0.15,
    "cholesterol":     0.12,
    "blood_sugar":     0.15,
    "bmi":             0.12,
    "heart_rate":      0.08,
    "smoking":         0.10,
    "exercise_hours":  0.10,
    "stress_level":    0.08,
    "sleep_hours":     0.05,
    "alcohol_units":   0.05,
}

IDEAL_RANGES = {
    "blood_pressure":  (90,  120),
    "cholesterol":     (100, 200),
    "blood_sugar":     (70,  100),
    "bmi":             (18.5, 24.9),
    "heart_rate":      (60,   90),
    "smoking":         (0,     0),
    "exercise_hours":  (3,    10),
    "stress_level":    (1,     4),
    "sleep_hours":     (7,     9),
    "alcohol_units":   (0,     7),
}

HEART_DISEASE_FEATURES = [
    "age", "gender", "blood_pressure", "cholesterol", "heart_rate",
    "chest_pain", "smoking", "family_history", "bmi", "stress_level"
]

DIABETES_FEATURES = [
    "age", "bmi", "blood_sugar", "blood_pressure", "cholesterol",
    "exercise_hours", "smoking", "family_history", "hba1c", "stress_level"
]

STROKE_FEATURES = [
    "age", "blood_pressure", "cholesterol", "bmi", "smoking",
    "heart_rate", "blood_sugar", "exercise_hours", "alcohol_units", "stress_level"
]

ALL_FEATURES = sorted(set(
    HEART_DISEASE_FEATURES + DIABETES_FEATURES + STROKE_FEATURES
))

SIMULATION_SCENARIOS = {
    1: {"name": "Quit Smoking",           "changes": {"smoking": 0}},
    2: {"name": "Increase Exercise",      "changes": {"exercise_hours": 5}},
    3: {"name": "Reduce Stress",          "changes": {"stress_level": -3}},
    4: {"name": "Healthy Diet",           "changes": {"cholesterol": -30, "blood_sugar": -20, "bmi": -2}},
    5: {"name": "Blood Pressure Control", "changes": {"blood_pressure": -20}},
    6: {"name": "Reduce Alcohol",         "changes": {"alcohol_units": -10}},
    7: {"name": "Optimal Lifestyle",      "changes": {
            "smoking": 0, "exercise_hours": 5, "stress_level": -3,
            "cholesterol": -30, "blood_sugar": -20, "bmi": -2,
            "blood_pressure": -20, "alcohol_units": -10
        }
    },
}

MONTE_CARLO_ITERATIONS = 1000
MONTE_CARLO_NOISE_STD  = 0.05

BATCH_OUTPUT_CSV = "output_charts/batch_results.csv"
