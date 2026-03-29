# CareerCompass — Design

## Architecture Overview

CareerCompass is a single-page Streamlit application with a co-located ML model. There is no backend server or database — all state is in-memory per session, and the model is persisted as a pickle file on disk.

```
career_compass/
├── app.py                      # Streamlit UI + prediction logic
├── train_model.py              # Standalone model training script
├── career_compass_dataset.csv  # Labeled training data
└── model.pkl                   # Serialized model + encoders (generated)
```

---

## Component Design

### 1. Model Layer (`model.pkl`)

Serialized via `pickle`, contains:
- `model`: a `RandomForestClassifier` (100 estimators, random_state=42)
- `encoders`: a dict of `LabelEncoder` instances keyed by column name (`programming_skills`, `areas_of_interest`, `hobbies`)

The model is trained on four features:

| Feature              | Type        | Encoding         |
|----------------------|-------------|------------------|
| programming_skills   | Categorical | LabelEncoder     |
| areas_of_interest    | Categorical | LabelEncoder     |
| academic_percentage  | Numeric     | None (raw float) |
| hobbies              | Categorical | LabelEncoder     |

Target: `career` (20 classes, string labels)

---

### 2. Training Script (`train_model.py`)

Standalone script. Reads the CSV, encodes categorical columns, trains the classifier, and writes `model.pkl`. Intended for offline use or retraining on updated data.

---

### 3. Application (`app.py`)

#### Model Loading
`load_or_train_model()` checks for `model.pkl` on startup. If found, deserializes and returns the model and encoders. If not, runs the training pipeline inline and saves the file before returning.

#### UI Layout
- Sidebar: app title, usage instructions, attribution
- Main area:
  - Header and description
  - Two-column form (dropdowns + slider)
  - Submit button
  - Result card (rendered via `st.markdown` with inline CSS)
  - Career description (`st.info`)
  - Profile summary (`st.columns` + `st.metric`)

#### Prediction Flow
```
User submits form
  → encode each categorical input using stored LabelEncoders
  → build a single-row DataFrame with the four features
  → model.predict() → career label
  → model.predict_proba() → confidence score (max probability)
  → render result card
```

#### Error Handling
Prediction is wrapped in a try/except block; any exception surfaces as `st.error`.

---

## Data Flow Diagram

```
[CSV Dataset]
     │
     ▼
[train_model.py / load_or_train_model()]
     │
     ▼
[model.pkl]  ←──────────────────────────────┐
     │                                       │
     ▼                                       │
[app.py startup: load model + encoders]      │
     │                                       │
     ▼                                       │
[User fills form]                            │
     │                                       │
     ▼                                       │
[Encode inputs → DataFrame]                  │
     │                                       │
     ▼                                       │
[RandomForestClassifier.predict()]           │
     │                                       │
     ▼                                       │
[Display: career + confidence + description] │
                                             │
              (retrain if pkl missing) ──────┘
```

---

## Career Labels

The app supports 20 career labels with hardcoded descriptions in `CAREER_DESCRIPTIONS`:

Software Engineer, Data Scientist, Web Developer, AI/ML Engineer, Data Analyst, Business Analyst, Financial Analyst, Marketing Manager, Entrepreneur, Doctor, Healthcare Professional, Teacher, Content Writer, Lawyer, Graphic Designer, Photographer, Musician, Mathematician, Environmental Scientist, Biologist.

---

## Design Decisions

- Random Forest was chosen for its robustness on small tabular datasets and built-in multi-class support.
- LabelEncoders are persisted alongside the model to ensure consistent encoding at inference time.
- Streamlit was chosen to minimize frontend complexity while delivering an interactive UI.
- Inline model training fallback in `app.py` ensures the app works out of the box without running `train_model.py` first.
