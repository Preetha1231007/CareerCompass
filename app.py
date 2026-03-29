import streamlit as st
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# Career descriptions
CAREER_DESCRIPTIONS = {
    "Software Engineer": "Design, develop, and maintain software systems and applications. You'll work with code daily to solve real-world problems.",
    "Data Scientist": "Analyze complex datasets to extract insights and build predictive models using statistics and machine learning.",
    "Web Developer": "Build and maintain websites and web applications, working on both frontend interfaces and backend logic.",
    "AI/ML Engineer": "Develop artificial intelligence and machine learning systems, including neural networks and intelligent algorithms.",
    "Data Analyst": "Interpret data, create visualizations, and generate reports to help organizations make informed decisions.",
    "Business Analyst": "Bridge the gap between business needs and technical solutions by analyzing processes and recommending improvements.",
    "Financial Analyst": "Evaluate financial data, market trends, and investment opportunities to guide financial decisions.",
    "Marketing Manager": "Plan and execute marketing strategies to promote products or services and grow brand awareness.",
    "Entrepreneur": "Build and run your own business, turning innovative ideas into products or services that create value.",
    "Doctor": "Diagnose and treat illnesses, working directly with patients to improve their health and well-being.",
    "Healthcare Professional": "Provide medical care and support to patients across various healthcare settings.",
    "Teacher": "Educate and inspire students, shaping the next generation through knowledge and mentorship.",
    "Content Writer": "Create engaging written content for blogs, websites, marketing materials, and more.",
    "Lawyer": "Represent clients in legal matters, interpret laws, and provide legal counsel and advocacy.",
    "Graphic Designer": "Create visual content — logos, illustrations, layouts — to communicate ideas and messages effectively.",
    "Photographer": "Capture moments and tell stories through the art of photography across various domains.",
    "Musician": "Create, perform, and record music, expressing creativity through sound and rhythm.",
    "Mathematician": "Solve abstract and applied problems using mathematical theory, computation, and analysis.",
    "Environmental Scientist": "Study the environment and develop solutions to address pollution, climate change, and conservation.",
    "Biologist": "Research living organisms and biological processes to advance our understanding of life sciences.",
}

def load_or_train_model():
    """Load existing model or train a new one from the dataset."""
    if os.path.exists("model.pkl"):
        with open("model.pkl", "rb") as f:
            data = pickle.load(f)
        return data["model"], data["encoders"]

    # Train if model doesn't exist
    df = pd.read_csv("career_compass_dataset.csv")
    encoders = {}
    categorical_cols = ["programming_skills", "areas_of_interest", "hobbies"]

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = df[["programming_skills", "areas_of_interest", "academic_percentage", "hobbies"]]
    y = df["career"]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    with open("model.pkl", "wb") as f:
        pickle.dump({"model": model, "encoders": encoders}, f)

    return model, encoders


def get_encoder_options(encoders, col):
    """Return sorted list of known labels for a given encoder."""
    return sorted(encoders[col].classes_.tolist())


# Page config
st.set_page_config(page_title="CareerCompass", page_icon="🧭", layout="centered")

# Load model
model, encoders = load_or_train_model()

# Sidebar
with st.sidebar:
    st.title("🧭 CareerCompass")
    st.markdown("---")
    st.subheader("How to use")
    st.markdown(
        """
        1. Fill in your **programming skills** level
        2. Select your **area of interest**
        3. Enter your **academic percentage**
        4. Pick your **hobby**
        5. Click **Find My Career Path**
        """
    )
    st.markdown("---")
    st.caption("Powered by Random Forest · scikit-learn")

# Main content
st.title("🧭 CareerCompass")
st.subheader("Discover the career path that's right for you")
st.markdown("Fill in the form below and let the model guide you toward your ideal career.")
st.markdown("---")

with st.form("career_form"):
    col1, col2 = st.columns(2)

    with col1:
        programming_skills = st.selectbox(
            "💻 Programming Skills",
            options=get_encoder_options(encoders, "programming_skills"),
            help="Your current level of programming knowledge"
        )
        areas_of_interest = st.selectbox(
            "🎯 Area of Interest",
            options=get_encoder_options(encoders, "areas_of_interest"),
            help="The field you're most passionate about"
        )

    with col2:
        academic_percentage = st.slider(
            "📊 Academic Percentage",
            min_value=40,
            max_value=100,
            value=75,
            step=1,
            help="Your overall academic score (%)"
        )
        hobbies = st.selectbox(
            "🎨 Hobbies",
            options=get_encoder_options(encoders, "hobbies"),
            help="What you enjoy doing in your free time"
        )

    submitted = st.form_submit_button("🔍 Find My Career Path", use_container_width=True)

# Prediction
if submitted:
    try:
        # Encode inputs
        ps_encoded = encoders["programming_skills"].transform([programming_skills])[0]
        ai_encoded = encoders["areas_of_interest"].transform([areas_of_interest])[0]
        hb_encoded = encoders["hobbies"].transform([hobbies])[0]

        input_data = pd.DataFrame([[ps_encoded, ai_encoded, academic_percentage, hb_encoded]],
                                   columns=["programming_skills", "areas_of_interest", "academic_percentage", "hobbies"])

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        confidence = round(max(probabilities) * 100, 1)

        st.markdown("---")
        st.success("Career prediction complete!")

        st.markdown(
            f"""
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                        padding: 2rem; border-radius: 12px; text-align: center; color: white; margin: 1rem 0;">
                <h2 style="margin: 0; font-size: 1.2rem; opacity: 0.85;">Your Recommended Career Path</h2>
                <h1 style="margin: 0.5rem 0; font-size: 2rem;">🎓 {prediction}</h1>
                <p style="margin: 0; opacity: 0.8;">Confidence: {confidence}%</p>
            </div>
            """,
            unsafe_allow_html=True
        )

        description = CAREER_DESCRIPTIONS.get(prediction, "A rewarding career with great growth potential.")
        st.info(f"**About this career:** {description}")

        st.markdown("#### Your Profile Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Programming", programming_skills)
        c2.metric("Interest", areas_of_interest)
        c3.metric("Academics", f"{academic_percentage}%")
        c4.metric("Hobby", hobbies)

    except Exception as e:
        st.error(f"Something went wrong during prediction: {e}")
