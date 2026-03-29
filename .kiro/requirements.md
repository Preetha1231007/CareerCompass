# CareerCompass — Requirements

## Overview

CareerCompass is a web-based career recommendation tool that predicts a suitable career path for a user based on their skills, interests, academic performance, and hobbies. It uses a machine learning model trained on a labeled dataset and exposes the predictions through an interactive Streamlit UI.

---

## Functional Requirements

### FR-1: Career Prediction
- The system must accept four inputs from the user: programming skill level, area of interest, academic percentage, and hobby.
- The system must predict a career from a fixed set of 20 known career labels.
- The system must display the predicted career along with a confidence percentage.

### FR-2: Input Form
- Programming skills, areas of interest, and hobbies must be presented as dropdown selects populated from the trained encoder's known classes.
- Academic percentage must be a slider ranging from 40 to 100.
- The form must be submitted via a single button.

### FR-3: Result Display
- The predicted career must be shown prominently with a styled card.
- A short description of the predicted career must be displayed.
- A profile summary showing all four input values must be shown as metrics.

### FR-4: Model Loading
- The app must load a pre-trained model from `model.pkl` if it exists.
- If `model.pkl` is not found, the app must train a new model from `career_compass_dataset.csv` and save it.

### FR-5: Model Training (standalone)
- `train_model.py` must independently train and serialize the model and encoders to `model.pkl`.

---

## Non-Functional Requirements

### NFR-1: Performance
- Model loading and prediction must complete within 2 seconds under normal conditions.

### NFR-2: Usability
- The UI must be usable without any prior technical knowledge.
- Input options must be clearly labeled with helper text.

### NFR-3: Portability
- The application must run on any system with Python 3.8+ and the required dependencies installed.

---

## Dataset Requirements

- The dataset (`career_compass_dataset.csv`) must contain the columns: `programming_skills`, `areas_of_interest`, `academic_percentage`, `hobbies`, `career`.
- Categorical columns (`programming_skills`, `areas_of_interest`, `hobbies`) must be label-encoded before training.

---

## Dependencies

- Python 3.8+
- streamlit
- pandas
- scikit-learn
- pickle (stdlib)
