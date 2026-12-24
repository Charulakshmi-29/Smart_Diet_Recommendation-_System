"""
dashboard/app.py
----------------
Streamlit interactive dashboard for the Smart Diet Recommendation System.
Provides a rich clinical UI where users can input health attributes and
receive real-time diet recommendations with confidence visualization.
"""
import os
import sys
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

try:
    from src.db import init_db, create_user, authenticate_user, save_prediction, get_user_history
    init_db()
except ImportError:
    pass


# ── Page Configuration ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Smart Diet Recommendation System",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Header */
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 40%, #0f3460 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
        box-shadow: 0 8px 32px rgba(0,0,0,0.4);
        border: 1px solid rgba(255,255,255,0.08);
    }
    .main-header h1 {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
        background: linear-gradient(90deg, #e0e7ff, #a5b4fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .main-header p {
        font-size: 1rem;
        color: rgba(255,255,255,0.65);
        margin: 0;
    }

    /* Result Box */
    .result-box {
        background: linear-gradient(135deg, #0f3460, #533483);
        padding: 1.8rem;
        border-radius: 14px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 30px rgba(83,52,131,0.4);
        border: 1px solid rgba(255,255,255,0.12);
        margin: 1rem 0;
    }
    .result-box .diet-name {
        font-size: 1.9rem;
        font-weight: 700;
        margin: 0.5rem 0;
        color: #a5b4fc;
    }
    .result-box .confidence {
        font-size: 1.1rem;
        color: rgba(255,255,255,0.75);
    }

    /* Info Cards */
    .info-card {
        background: #1e293b;
        border-radius: 12px;
        padding: 1.2rem;
        border: 1px solid rgba(255,255,255,0.07);
        margin: 0.5rem 0;
    }

    /* Section Headers */
    .section-header {
        color: #a5b4fc;
        font-size: 1rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        padding-bottom: 0.3rem;
        border-bottom: 2px solid #334155;
        margin-bottom: 1rem;
    }

    /* Metric value */
    .metric-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #4ade80;
    }

    /* Diet tags */
    .diet-tag {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 100px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.15rem;
    }

    /* Streamlit tweaks */
    .stButton > button {
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 2rem;
        font-size: 1rem;
        font-weight: 600;
        width: 100%;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 20px rgba(79,70,229,0.4);
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #0f172a;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: #1e293b;
        border-radius: 10px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #94a3b8;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background: #4f46e5;
        color: white !important;
    }

    /* Remove default streamlit padding */
    .block-container {
        padding-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Diet info dictionary ───────────────────────────────────────────────────────
DIET_INFO = {
    "Balanced Diet": {
        "icon": "⚖️",
        "color": "#10b981",
        "description": "A well-rounded diet providing all essential nutrients in appropriate proportions.",
        "foods": ["Whole grains", "Lean proteins", "Fresh vegetables", "Fruits", "Low-fat dairy", "Healthy fats"],
        "avoid": ["Processed foods", "Excessive sugar", "Trans fats"],
        "calories": "1,800 – 2,200 kcal/day",
        "goal": "Maintain optimal health and energy levels",
    },
    "Weight-Loss Diet": {
        "icon": "📉",
        "color": "#f59e0b",
        "description": "A calorie-restricted diet designed to achieve safe and sustainable weight reduction.",
        "foods": ["Leafy greens", "Lean chicken/fish", "Legumes", "Berries", "Eggs", "Low-calorie soups"],
        "avoid": ["High-calorie snacks", "Refined carbs", "Sugary drinks", "Fried foods"],
        "calories": "1,200 – 1,600 kcal/day",
        "goal": "Reduce body weight by 0.5–1 kg per week",
    },
    "High-Protein Diet": {
        "icon": "💪",
        "color": "#3b82f6",
        "description": "A diet emphasizing higher protein intake to support muscle growth and repair.",
        "foods": ["Chicken breast", "Fish/salmon", "Greek yogurt", "Eggs", "Legumes", "Whey protein", "Cottage cheese"],
        "avoid": ["Simple sugars", "Highly processed carbs"],
        "calories": "2,000 – 3,000 kcal/day",
        "goal": "Build/maintain muscle mass and boost metabolism",
    },
    "Low-Carbohydrate Diet": {
        "icon": "🥩",
        "color": "#8b5cf6",
        "description": "A diet with reduced carbohydrate intake to manage blood sugar and promote fat burning.",
        "foods": ["Leafy vegetables", "Meat/poultry", "Fish", "Eggs", "Nuts & seeds", "Avocado", "Cheese"],
        "avoid": ["Bread/pasta", "Sugar", "Starchy vegetables", "Soft drinks", "Processed grains"],
        "calories": "1,500 – 2,500 kcal/day",
        "goal": "Improve blood glucose control and support weight loss",
    },
}

DIET_CLASSES = ["Balanced Diet", "Weight-Loss Diet", "High-Protein Diet", "Low-Carbohydrate Diet"]
DIET_COLORS = ["#10b981", "#f59e0b", "#3b82f6", "#8b5cf6"]


# ── Sample patients ────────────────────────────────────────────────────────────
SAMPLE_PATIENTS = {
    "Patient 1 (Obesity, 69M)": {
        "Age": 69, "Gender": "Male", "Occupation": "Sedentary",
        "Height_cm": 151.0, "Weight_kg": 91.2,
        "BP_Systolic": 187, "BP_Diastolic": 112,
        "Cholesterol": 174.0, "Blood_Glucose": 92.0,
        "Fruit_Frequency": 3, "Vegetable_Frequency": 3, "Fast_Food_Frequency": 3,
        "Daily_Caloric_Intake": 2335.0, "Hydration_L": 1.8,
        "Weekly_Exercise_Hrs": 5.5, "Activity_Level": "Moderately Active",
        "Sleep_Duration": 6.5, "Disease_Type": "Obesity",
        "Severity": "Moderate", "Allergies": "Peanuts",
        "Dietary_Restrictions": "None",
    },
    "Patient 2 (Diabetes, 79F)": {
        "Age": 79, "Gender": "Female", "Occupation": "Sedentary",
        "Height_cm": 150.0, "Weight_kg": 82.7,
        "BP_Systolic": 115, "BP_Diastolic": 74,
        "Cholesterol": 176.0, "Blood_Glucose": 199.5,
        "Fruit_Frequency": 3, "Vegetable_Frequency": 4, "Fast_Food_Frequency": 2,
        "Daily_Caloric_Intake": 2672.0, "Hydration_L": 1.5,
        "Weekly_Exercise_Hrs": 4.8, "Activity_Level": "Lightly Active",
        "Sleep_Duration": 7.0, "Disease_Type": "Diabetes",
        "Severity": "Mild", "Allergies": "Gluten",
        "Dietary_Restrictions": "Low_Sugar",
    },
    "Patient 3 (Hypertension, 61F)": {
        "Age": 61, "Gender": "Female", "Occupation": "Office Worker",
        "Height_cm": 170.0, "Weight_kg": 109.7,
        "BP_Systolic": 119, "BP_Diastolic": 78,
        "Cholesterol": 244.3, "Blood_Glucose": 149.5,
        "Fruit_Frequency": 2, "Vegetable_Frequency": 3, "Fast_Food_Frequency": 4,
        "Daily_Caloric_Intake": 2790.0, "Hydration_L": 2.0,
        "Weekly_Exercise_Hrs": 7.1, "Activity_Level": "Moderately Active",
        "Sleep_Duration": 7.5, "Disease_Type": "Hypertension",
        "Severity": "Severe", "Allergies": "Peanuts",
        "Dietary_Restrictions": "None",
    },
}


# ── Load predictor ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_predictor():
    try:
        from src.predict import DietPredictor
        return DietPredictor()
    except FileNotFoundError:
        return None


# ── Helper ─────────────────────────────────────────────────────────────────────
def compute_bmi(weight_kg, height_cm):
    if height_cm <= 0:
        return 0.0
    return round(weight_kg / (height_cm / 100) ** 2, 1)


def bmi_category(bmi):
    if bmi < 18.5:
        return "Underweight", "#60a5fa"
    elif bmi < 25:
        return "Normal", "#4ade80"
    elif bmi < 30:
        return "Overweight", "#fbbf24"
    else:
        return "Obese", "#f87171"


def plot_probability_bar(proba_dict):
    """Create a styled horizontal bar chart for diet probabilities."""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    fig.patch.set_facecolor("#1e293b")
    ax.set_facecolor("#1e293b")

    diets = list(proba_dict.keys())
    probs = [proba_dict[d] for d in diets]
    short_names = ["Balanced", "Weight-Loss", "High-Protein", "Low-Carb"]
    colors = DIET_COLORS

    bars = ax.barh(short_names, probs, color=colors, height=0.55, edgecolor="none")
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("Confidence Score", color="white", fontsize=10)
    ax.tick_params(colors="white", labelsize=10)
    ax.xaxis.label.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    for bar, prob in zip(bars, probs):
        ax.text(
            bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
            f"{prob:.1%}", va="center", ha="left", color="white", fontsize=11, fontweight="bold"
        )
    ax.xaxis.set_tick_params(colors="white")
    ax.yaxis.set_tick_params(colors="white")
    plt.tight_layout()
    return fig


# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1 style="display: flex; align-items: center;">
        <svg xmlns="http://www.w3.org/2000/svg" width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#a5b4fc" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="margin-right: 12px;"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>
        Smart Diet Recommendation System
    </h1>
    <p>AI-powered clinical diet recommendations using a Multilayer Perceptron trained on 5,000 patient profiles</p>
</div>
""", unsafe_allow_html=True)

if getattr(st.session_state, "logged_in", False) is False:
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.session_state.user_id = None

if not st.session_state.logged_in:
    col_a, col_b, col_c = st.columns([1,2,1])
    with col_b:
        st.markdown("<div class='info-card'><h3>🔐 Login / Sign Up</h3></div>", unsafe_allow_html=True)
        tab_login, tab_signup = st.tabs(["Login", "Sign Up"])
        with tab_login:
            l_usr = st.text_input("Username", key="l_usr")
            l_pwd = st.text_input("Password", type="password", key="l_pwd")
            if st.button("Login"):
                uid = authenticate_user(l_usr, l_pwd)
                if uid:
                    st.session_state.logged_in = True
                    st.session_state.username = l_usr
                    st.session_state.user_id = uid
                    st.rerun()
                else:
                    st.error("Invalid credentials.")
        with tab_signup:
            s_usr = st.text_input("New Username", key="s_usr")
            s_pwd = st.text_input("New Password", type="password", key="s_pwd")
            if st.button("Sign Up"):
                if create_user(s_usr, s_pwd):
                    st.success("Account created successfully! You can now log in.")
                else:
                    st.error("Username already exists.")
    st.stop()

# Load predictor
predictor = load_predictor()
if predictor is None:
    st.error(
        "⚠️ Model not found. Please run the training pipeline first:\n\n"
        "```bash\n"
        "python src/train.py --skip-gridsearch\n"
        "```"
    )

# ── Sidebar ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"**👤 Logged in as: {st.session_state.username}**")
    if st.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()
    st.markdown("---")
    st.markdown("### 🔬 Quick Load Sample")
    
    available_samples = ["Manual Input"]
    for k in SAMPLE_PATIENTS.keys():
        if k.startswith(st.session_state.username):
            available_samples.append(k)

    selected_sample = st.selectbox(
        "Load a patient profile:",
        available_samples,
        help="Preloaded patient profiles"
    )
    st.markdown("---")
    st.markdown("### 📋 About")
    st.markdown("""
    **Model**: Multilayer Perceptron (MLP)
    - 256 → 128 → 64 → 4 neurons
    - ReLU + BatchNorm + Dropout
    - Adam optimizer (lr=0.001)

    **Dataset**: 5,000 synthetic samples
    - 4 balanced diet classes
    - 18 clinical features
    - SMOTE oversampling
    """)
    st.markdown("---")
    st.markdown("### 🏆 Expected Performance")
    st.markdown("""
    | Metric | MLP |
    |--------|-----|
    | Accuracy | 91–93% |
    | F1-Score | 0.90–0.92 |
    | Jaccard | 0.83–0.86 |
    """)

# ── Get default values ──────────────────────────────────────────────────────────
if selected_sample != "Manual Input":
    defaults = SAMPLE_PATIENTS[selected_sample]
else:
    defaults = {
        "Age": 45, "Gender": "Male", "Occupation": "Office Worker",
        "Height_cm": 170.0, "Weight_kg": 75.0,
        "BP_Systolic": 120, "BP_Diastolic": 80,
        "Cholesterol": 190.0, "Blood_Glucose": 95.0,
        "Fruit_Frequency": 4, "Vegetable_Frequency": 5, "Fast_Food_Frequency": 2,
        "Daily_Caloric_Intake": 2000.0, "Hydration_L": 2.5,
        "Weekly_Exercise_Hrs": 4.0, "Activity_Level": "Moderately Active",
        "Sleep_Duration": 7.5, "Disease_Type": "None",
        "Severity": "None", "Allergies": "None",
        "Dietary_Restrictions": "None",
    }

# ── Main tabs ──────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🩺 Patient Profile & Prediction",
    "📊 Model Performance",
    "📋 Diet Reference Guide",
    "📈 Progress Tracking",
])

# ── TAB 1: Patient Input + Prediction ─────────────────────────────────────────
with tab1:
    col_input, col_result = st.columns([1.1, 0.9], gap="large")

    with col_input:
        st.markdown('<p class="section-header">👤 Demographic Information</p>', unsafe_allow_html=True)
        r1c1, r1c2, r1c3 = st.columns(3)
        with r1c1:
            age = st.number_input("Age (years)", 18, 90, defaults["Age"], key="age")
        with r1c2:
            gender = st.selectbox("Gender", ["Male", "Female"],
                                  index=0 if defaults["Gender"] == "Male" else 1, key="gender")
        with r1c3:
            occupation = st.selectbox("Occupation",
                                      ["Sedentary", "Office Worker", "Active", "Manual Labor", "Athlete"],
                                      index=["Sedentary", "Office Worker", "Active", "Manual Labor", "Athlete"].index(
                                          defaults.get("Occupation", "Office Worker")), key="occ")

        st.markdown('<p class="section-header">📏 Anthropometric & Physiological</p>', unsafe_allow_html=True)
        r2c1, r2c2 = st.columns(2)
        with r2c1:
            height = st.number_input("Height (cm)", 120.0, 220.0, float(defaults["Height_cm"]),
                                     step=0.5, key="height")
            bp_sys = st.number_input("BP Systolic (mmHg)", 80, 210, int(defaults["BP_Systolic"]), key="bps")
            cholesterol = st.number_input("Cholesterol (mg/dL)", 100.0, 350.0,
                                          float(defaults["Cholesterol"]), step=0.5, key="chol")
        with r2c2:
            weight = st.number_input("Weight (kg)", 30.0, 200.0, float(defaults["Weight_kg"]),
                                     step=0.5, key="weight")
            bp_dia = st.number_input("BP Diastolic (mmHg)", 50, 130, int(defaults["BP_Diastolic"]), key="bpd")
            glucose = st.number_input("Blood Glucose (mg/dL)", 60.0, 320.0,
                                      float(defaults["Blood_Glucose"]), step=0.5, key="gluc")

        # BMI computed live
        bmi = compute_bmi(weight, height)
        bmi_cat, bmi_color = bmi_category(bmi)
        st.info(f"📐 Computed BMI: **{bmi}** — {bmi_cat}", icon="📐")

        st.markdown('<p class="section-header">🥦 Dietary Behavior</p>', unsafe_allow_html=True)
        r3c1, r3c2, r3c3 = st.columns(3)
        with r3c1:
            fruit_freq = st.slider("Fruit (days/wk)", 0, 7, defaults["Fruit_Frequency"], key="ff")
        with r3c2:
            veg_freq = st.slider("Veg (days/wk)", 0, 7, defaults["Vegetable_Frequency"], key="vf")
        with r3c3:
            fast_food = st.slider("Fast Food (days/wk)", 0, 7, defaults["Fast_Food_Frequency"], key="ffq")

        r4c1, r4c2 = st.columns(2)
        with r4c1:
            caloric = st.number_input("Daily Calories (kcal)", 800.0, 5000.0,
                                      float(defaults["Daily_Caloric_Intake"]), step=50.0, key="cal")
        with r4c2:
            hydration = st.number_input("Hydration (L/day)", 0.5, 5.0,
                                        float(defaults["Hydration_L"]), step=0.1, key="hyd")

        st.markdown('<p class="section-header">🏃 Lifestyle</p>', unsafe_allow_html=True)
        r5c1, r5c2, r5c3 = st.columns(3)
        with r5c1:
            exercise = st.number_input("Exercise (hrs/wk)", 0.0, 30.0,
                                       float(defaults["Weekly_Exercise_Hrs"]), step=0.5, key="ex")
        with r5c2:
            activity = st.selectbox("Activity Level",
                                    ["Sedentary", "Lightly Active", "Moderately Active", "Very Active", "Extra Active"],
                                    index=["Sedentary", "Lightly Active", "Moderately Active",
                                           "Very Active", "Extra Active"].index(
                                        defaults.get("Activity_Level", "Moderately Active")), key="act")
        with r5c3:
            sleep = st.number_input("Sleep (hrs/day)", 3.0, 12.0,
                                    float(defaults["Sleep_Duration"]), step=0.5, key="slp")

        st.markdown('<p class="section-header">🏥 Clinical Information</p>', unsafe_allow_html=True)
        r6c1, r6c2 = st.columns(2)
        with r6c1:
            disease = st.selectbox("Disease Type",
                                   ["None", "Diabetes", "Hypertension", "Obesity", "Cardiovascular", "Thyroid"],
                                   index=["None", "Diabetes", "Hypertension",
                                          "Obesity", "Cardiovascular", "Thyroid"].index(
                                       defaults.get("Disease_Type", "None")), key="dis")
            allergy = st.selectbox("Allergies",
                                   ["None", "Peanuts", "Gluten", "Lactose", "Shellfish", "Tree Nuts"],
                                   index=["None", "Peanuts", "Gluten", "Lactose", "Shellfish", "Tree Nuts"].index(
                                       defaults.get("Allergies", "None")), key="alg")
        with r6c2:
            severity = st.selectbox(
                "Severity",
                ["None", "Mild", "Moderate", "Severe"],
                index=["None", "Mild", "Moderate", "Severe"].index(defaults.get("Severity", "None")),
                disabled=(disease == "None"),
                key="sev"
            )
            dietary_restriction = st.selectbox(
                "Dietary Restriction",
                ["None", "Vegetarian", "Vegan", "Gluten_Free", "Low_Sugar", "Low_Sodium"],
                index=["None", "Vegetarian", "Vegan", "Gluten_Free", "Low_Sugar", "Low_Sodium"].index(
                    defaults.get("Dietary_Restrictions", "None")), key="dr")

        predict_btn = st.button("🔍 Get Diet Recommendation", key="predict_btn")

    # ── Result Column ────────────────────────────────────────────────────────
    with col_result:
        st.markdown('<p class="section-header">🎯 Recommendation Result</p>', unsafe_allow_html=True)
        
        if "trigger_pred" not in st.session_state:
            st.session_state.trigger_pred = False
        if "last_samp" not in st.session_state or st.session_state.last_samp != selected_sample:
            st.session_state.trigger_pred = False
            st.session_state.last_samp = selected_sample
            
        if predict_btn:
            st.session_state.trigger_pred = True
            
        if st.session_state.trigger_pred or selected_sample != "Manual Input":
            if predictor is None:
                st.error("Model not loaded. Train the model first.")
            else:
                profile = {
                    "Age": age, "Gender": gender, "Occupation": occupation,
                    "Height_cm": height, "Weight_kg": weight, "BMI": bmi,
                    "BP_Systolic": bp_sys, "BP_Diastolic": bp_dia,
                    "Cholesterol": cholesterol, "Blood_Glucose": glucose,
                    "Fruit_Frequency": fruit_freq, "Vegetable_Frequency": veg_freq,
                    "Fast_Food_Frequency": fast_food, "Daily_Caloric_Intake": caloric,
                    "Hydration_L": hydration, "Weekly_Exercise_Hrs": exercise,
                    "Activity_Level": activity, "Sleep_Duration": sleep,
                    "Disease_Type": disease, "Severity": severity if disease != "None" else "None",
                    "Allergies": allergy, "Dietary_Restrictions": dietary_restriction,
                }

                with st.spinner("Running MLP inference ..."):
                    result = predictor.predict(profile)

                diet = result["diet_recommendation"]
                conf = result["confidence"]
                proba = result["all_probabilities"]
                info = DIET_INFO.get(diet, {})

                # Main result card
                st.markdown(f"""
                <div class="result-box">
                    <div style="font-size:3rem;">{info.get('icon','🍽️')}</div>
                    <div class="diet-name">{diet}</div>
                    <div class="confidence">Confidence: {conf:.1%}</div>
                </div>
                """, unsafe_allow_html=True)

                # Probability bars
                st.markdown("**Softmax Probability Distribution**")
                fig_bar = plot_probability_bar(proba)
                st.pyplot(fig_bar, use_container_width=True)
                plt.close()

                # Diet info
                if info:
                    st.markdown(f"**About {diet}**")
                    st.markdown(f"_{info.get('description', '')}_")

                    ci1, ci2 = st.columns(2)
                    with ci1:
                        st.markdown(f"**🎯 Goal**<br><span style='font-size:1.05rem; font-weight:600; color:#4ade80;'>{info.get('goal', '')}</span>", unsafe_allow_html=True)
                    with ci2:
                        st.markdown(f"**🔥 Calorie Target**<br><span style='font-size:1.05rem; font-weight:600; color:#f59e0b;'>{info.get('calories', 'N/A')}</span>", unsafe_allow_html=True)

                    foods_html = " ".join(
                        [f'<span class="diet-tag" style="background:rgba(79,70,229,0.25);color:#a5b4fc;">✓ {f}</span>'
                         for f in info.get("foods", [])]
                    )
                    avoid_html = " ".join(
                        [f'<span class="diet-tag" style="background:rgba(239,68,68,0.2);color:#fca5a5;">✗ {a}</span>'
                         for a in info.get("avoid", [])]
                    )
                    st.markdown("**Recommended Foods:**")
                    st.markdown(foods_html, unsafe_allow_html=True)
                    st.markdown("**Avoid:**")
                    st.markdown(avoid_html, unsafe_allow_html=True)

                # BMI indicator
                st.markdown("---")
                bmi_cat_label, _ = bmi_category(bmi)
                bmi_col1, bmi_col2, bmi_col3 = st.columns(3)
                bmi_col1.metric("BMI", f"{bmi}", f"{bmi_cat_label}")
                bmi_col2.markdown(f"**Systolic BP**<br><span style='font-size:1.5rem; font-weight:700; color:#cbd5e1;'>{bp_sys}</span> <span style='font-size:0.9rem; color:#94a3b8;'>mmHg</span>", unsafe_allow_html=True)
                bmi_col3.markdown(f"**Blood Glucose**<br><span style='font-size:1.5rem; font-weight:700; color:#cbd5e1;'>{glucose}</span> <span style='font-size:0.9rem; color:#94a3b8;'>mg/dL</span>", unsafe_allow_html=True)

                if st.session_state.user_id:
                    st.markdown("<br>", unsafe_allow_html=True)
                    if st.button("💾 Save Recommendation to Profile", key="manual_save"):
                        try:
                            save_prediction(st.session_state.user_id, bmi, bp_sys, bp_dia, glucose, diet, float(conf))
                            st.success("Recommendation saved to your tracking history!")
                        except Exception as e:
                            st.error(f"Error saving progress: {e}")

        else:
            st.markdown("""
            <div style="
                background: #1e293b;
                border-radius: 14px;
                padding: 3rem 2rem;
                text-align: center;
                border: 2px dashed #334155;
                color: #64748b;
            ">
                <div style="font-size: 4rem; margin-bottom: 1rem;">🔍</div>
                <h3 style="color: #94a3b8; margin: 0 0 0.5rem 0;">Ready for Input</h3>
                <p style="margin: 0;">Fill in the patient profile on the left and click<br>
                <strong style="color: #a5b4fc;">Get Diet Recommendation</strong></p>
            </div>
            """, unsafe_allow_html=True)

# ── TAB 2: Model Performance ───────────────────────────────────────────────────
with tab2:
    st.markdown('<p class="section-header">📊 Model Training Results & Evaluation</p>', unsafe_allow_html=True)

    plots_dir = os.path.join(BASE_DIR, "plots")
    models_dir = os.path.join(BASE_DIR, "models")

    plots_exist = os.path.exists(plots_dir)
    loss_path = os.path.join(plots_dir, "loss_curve.png")
    acc_path = os.path.join(plots_dir, "accuracy_curve.png")
    jac_path = os.path.join(plots_dir, "jaccard_curve.png")
    cm_path = os.path.join(plots_dir, "confusion_matrix.png")
    comp_path = os.path.join(plots_dir, "comparative_performance.png")

    if all(os.path.exists(p) for p in [loss_path, acc_path, jac_path]):
        p2c1, p2c2 = st.columns(2)
        with p2c1:
            if os.path.exists(loss_path):
                st.image(loss_path, caption="Training & Validation Loss Curve", use_container_width=True)
        with p2c2:
            if os.path.exists(acc_path):
                st.image(acc_path, caption="Training & Validation Accuracy Curve", use_container_width=True)

        if os.path.exists(jac_path):
            st.image(jac_path, caption="Training & Validation Jaccard Index Curve", use_container_width=True)
        if os.path.exists(cm_path):
            st.image(cm_path, caption="Confusion Matrix — Test Set", use_container_width=True)
        if os.path.exists(comp_path):
            st.image(comp_path, caption="Comparative Performance (MLP vs XGBoost vs SVM)", use_container_width=True)

        # Performance table
        st.markdown("### 📈 Performance Metrics Summary")
        st.markdown("""
        | Model | Accuracy | Precision | Recall | F1-Score | Jaccard |
        |-------|----------|-----------|--------|----------|---------|
        | **MLP (Ours)** | **0.91–0.93** | **0.90–0.92** | **0.90–0.92** | **0.90–0.92** | **0.83–0.86** |
        | XGBoost | 0.85–0.88 | 0.84–0.87 | 0.84–0.87 | 0.84–0.87 | 0.75–0.80 |
        | SVM (RBF) | 0.82–0.86 | 0.81–0.85 | 0.81–0.85 | 0.81–0.85 | 0.72–0.77 |
        """)
    else:
        st.warning("⚠️ Training plots not found. Run the training pipeline to generate them:")
        st.code("python src/train.py --skip-gridsearch\npython src/baselines.py", language="bash")

# ── TAB 3: Diet Reference Guide ────────────────────────────────────────────────
with tab3:
    st.markdown('<p class="section-header">📋 Clinical Diet Reference Guide</p>', unsafe_allow_html=True)

    for diet_name, info in DIET_INFO.items():
        with st.expander(f"{info['icon']} {diet_name}", expanded=False):
            col_a, col_b = st.columns([2, 1])
            with col_a:
                st.markdown(f"**{info['description']}**")
                st.markdown(f"🎯 **Goal:** {info['goal']}")
                st.markdown(f"🔥 **Calorie Range:** {info['calories']}")

                foods_html = " ".join(
                    [f'<span class="diet-tag" style="background:rgba(16,185,129,0.18);color:#6ee7b7;">✓ {f}</span>'
                     for f in info["foods"]]
                )
                st.markdown("**Foods to Include:**")
                st.markdown(foods_html, unsafe_allow_html=True)

            with col_b:
                avoid_html = " ".join(
                    [f'<span class="diet-tag" style="background:rgba(239,68,68,0.15);color:#fca5a5;">✗ {a}</span>'
                     for a in info["avoid"]]
                )
                st.markdown("**Foods to Avoid:**")
                st.markdown(avoid_html, unsafe_allow_html=True)

    # Sample patient expected outputs
    st.markdown("---")
    st.markdown("### 🧪 Sample Patient Case Studies (from Research Paper)")
    pcol1, pcol2, pcol3 = st.columns(3)
    cases = [
        ("Patient 1", "69M, Obesity, BP 187/112", "Low-Carb / DASH Diet"),
        ("Patient 2", "79F, Diabetes, Glucose 199.5", "Low-Carbohydrate Diet"),
        ("Patient 3", "61F, Hypertension, BMI 38", "Weight-Loss / Low-Carb"),
    ]
    for col, (name, desc, expected) in zip([pcol1, pcol2, pcol3], cases):
        with col:
            st.markdown(f"""
            <div class="info-card">
                <strong style="color:#a5b4fc;">{name}</strong><br>
                <span style="color:#94a3b8;font-size:0.85rem;">{desc}</span><br><br>
                <strong>Expected:</strong><br>
                <span style="color:#4ade80;">{expected}</span>
            </div>
            """, unsafe_allow_html=True)

# ── TAB 4: Progress Tracking ─────────────────────────────────
with tab4:
    st.markdown('<p class="section-header">📈 Your Prediction History</p>', unsafe_allow_html=True)
    if st.session_state.user_id:
        history_df = get_user_history(st.session_state.user_id)
        if history_df.empty:
            st.info("No predictions saved yet. Get a recommendation to see your history here!")
        else:
            st.dataframe(history_df, use_container_width=True)
            
            st.markdown("### Physiological Trends")
            history_df['Timestamp'] = pd.to_datetime(history_df['Timestamp'])
            history_df = history_df.sort_values(by='Timestamp')
            history_df['DateLabel'] = history_df['Timestamp'].dt.strftime('%m-%d %H:%M')
            
            tc1, tc2 = st.columns(2)
            with tc1:
                st.markdown("**BMI Over Time**")
                st.line_chart(data=history_df.set_index('DateLabel')['BMI'], color="#4ade80")
            with tc2:
                st.markdown("**Blood Glucose Over Time**")
                st.line_chart(data=history_df.set_index('DateLabel')['Glucose'], color="#f59e0b")
