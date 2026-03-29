# 🧭 CareerCompass

A machine learning-powered career recommendation app built with Streamlit. It predicts the most suitable career path based on your programming skills, interests, academic performance, and hobbies.

---

## Prerequisites

- Python 3.8 or higher
- pip

---

## Setup

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd career_compass
```

### 2. Create a virtual environment

```bash


```

Activate it:

- Windows:
  ```bash
  venv\Scripts\activate
  ```
- macOS/Linux:
  ```bash
  source venv/bin/activate
  ```

### 3. Install dependencies

```bash
pip install streamlit pandas scikit-learn
```

### 4. Train the model (optional)

A pre-trained `model.pkl` is included. If you want to retrain from scratch:

```bash
python train_model.py
```

This reads `career_compass_dataset.csv`, trains a Random Forest classifier, and saves `model.pkl`.

> If `model.pkl` is missing, the app will train it automatically on first launch.

### 5. Run the app

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## Usage

1. Select your **programming skill level**
2. Choose your **area of interest**
3. Set your **academic percentage** using the slider
4. Pick your **hobby**
5. Click **Find My Career Path**

The app will display your recommended career, a confidence score, and a brief description of the role.

---

## Project Structure

```
career_compass/
├── app.py                      # Streamlit app
├── train_model.py              # Standalone training script
├── career_compass_dataset.csv  # Training dataset
├── model.pkl                   # Serialized model + encoders
└── README.md
```

---

## Tech Stack

- [Streamlit](https://streamlit.io/) — UI framework
- [scikit-learn](https://scikit-learn.org/) — Random Forest classifier + Label Encoding
- [pandas](https://pandas.pydata.org/) — Data handling
