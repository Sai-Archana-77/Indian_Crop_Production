
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from google import genai

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AgriNexa | Smart Crop Prediction",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- LOAD MODEL ----------------

@st.cache_resource
def load_models():
    model = joblib.load("crop_production_model.pkl")
    encoders = joblib.load("crop_encoders.pkl")
    return model, encoders


model, encoders = load_models()

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 90% 5%, #d7f3df 0%, transparent 27%),
        linear-gradient(135deg, #f4fbf5, #edf7ef, #ffffff);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #103d2b, #176344);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    background: linear-gradient(120deg, #103d2b, #237a4e);
    padding: 42px 38px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 12px 30px rgba(16,61,43,0.15);
}

.hero h1 {
    font-size: 38px;
    font-weight: 800;
    color: white;
}

.hero p {
    color: #d9f3e2;
    font-size: 16px;
}

.section-title {
    color: #164b32;
    font-size: 25px;
    font-weight: 800;
    margin: 20px 0;
}

.info-card {
    background: rgba(255,255,255,0.9);
    border: 1px solid #d9eadd;
    border-radius: 17px;
    padding: 22px;
    min-height: 145px;
    box-shadow: 0 5px 18px rgba(20,70,40,0.05);
}

.info-card h3 {
    color: #185b39;
    font-size: 18px;
}

.info-card p {
    color: #64776b;
    font-size: 14px;
}

.result-card {
    background: linear-gradient(120deg, #12452f, #258354);
    border-radius: 20px;
    padding: 30px;
    color: white;
    margin-top: 25px;
    box-shadow: 0 10px 28px rgba(20,90,55,0.18);
}

.result-card h2 {
    color: #d5f5df;
    font-size: 18px;
}

.result-card h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
}

div.stButton > button {
    background: linear-gradient(90deg, #176b43, #26945c);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
    font-weight: 700;
    width: 100%;
    transition: 0.25s;
}

div.stButton > button:hover {
    background: #10472e;
    color: white;
    border: none;
    transform: translateY(-2px);
}

div[data-testid="stForm"] {
    background: rgba(255,255,255,0.92);
    padding: 25px;
    border: 1px solid #dcebe0;
    border-radius: 18px;
}

.footer {
    text-align: center;
    color: #718278;
    padding: 30px 0 10px;
    font-size: 13px;
}

/* -------- PREMIUM FORM DESIGN -------- */

section.main > div.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

div[data-testid="stForm"] {
    background: rgba(255, 255, 255, 0.95);
    padding: 30px;
    border: 1px solid #d5eadd;
    border-radius: 20px;
    box-shadow: 0 8px 25px rgba(16, 61, 43, 0.07);
}

div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label {
    color: #164b32;
    font-weight: 700;
    font-size: 14px;
}

div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    border-radius: 10px;
    border-color: #c9dfd0;
    background: #ffffff;
}

div[data-testid="stNumberInput"] input {
    border-radius: 10px;
    border-color: #c9dfd0;
    background: #ffffff;
}

div[data-testid="stSelectbox"] [data-baseweb="select"]:hover {
    border-color: #26945c;
}

div[data-testid="stMetric"] {
    background: #ffffff;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #dcebe0;
    box-shadow: 0 4px 15px rgba(20, 70, 40, 0.05);
}

div[data-testid="stMetricLabel"] {
    color: #52705e;
    font-weight: 600;
}

div[data-testid="stMetricValue"] {
    color: #176b43;
    font-weight: 800;
}

/* -------- RESPONSIVE DESIGN -------- */

@media (max-width: 768px) {
    .hero {
        padding: 25px 20px;
    }

    .hero h1 {
        font-size: 27px;
    }

    div[data-testid="stForm"] {
        padding: 18px;
    }
}

/* -------- PREMIUM PREDICTION DASHBOARD -------- */

/* Prediction Button */
div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(100deg, #176b43, #26945c);
    color: white;
    border: none;
    border-radius: 12px;
    padding: 13px 25px;
    font-weight: 700;
    transition: 0.3s ease;
}

div[data-testid="stFormSubmitButton"] button:hover {
    background: linear-gradient(100deg, #10472e, #176b43);
    color: white;
    transform: translateY(-2px);
}

/* Result Card */
.result-card {
    background: linear-gradient(120deg, #103d2b, #26945c);
    padding: 35px;
    border-radius: 22px;
    box-shadow: 0 12px 30px rgba(16, 61, 43, 0.16);
    margin-top: 30px;
}

/* Analytics Heading */
div[data-testid="stMarkdownContainer"] h2 {
    color: #164b32;
    font-weight: 800;
}

/* Agricultural Summary Table */
div[data-testid="stDataFrame"] {
    border: 1px solid #d9eadd;
    border-radius: 14px;
    overflow: hidden;
}

/* Chart spacing */
div[data-testid="stArrowVegaLiteChart"],
div[data-testid="stVegaLiteChart"] {
    background: rgba(255,255,255,0.85);
    padding: 15px;
    border-radius: 16px;
    border: 1px solid #d9eadd;
}

/* -------- PREMIUM HOME PAGE -------- */

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(120deg, #103d2b, #176b43, #26945c);
    padding: 50px 42px;
    border-radius: 24px;
    box-shadow: 0 15px 35px rgba(16,61,43,0.18);
}

.hero h1 {
    font-size: 40px;
    letter-spacing: -1px;
    margin-bottom: 15px;
}

.hero p {
    line-height: 1.8;
}

.info-card {
    background: linear-gradient(145deg, #ffffff, #f3faf5);
    border: 1px solid #d9eadd;
    border-radius: 20px;
    padding: 25px;
    min-height: 175px;
    transition: all 0.3s ease;
    box-shadow: 0 5px 18px rgba(20,70,40,0.05);
}

.info-card:hover {
    transform: translateY(-7px);
    border-color: #26945c;
    box-shadow: 0 14px 28px rgba(20,90,55,0.12);
}

.info-card h3 {
    font-size: 19px;
    font-weight: 800;
    margin-bottom: 14px;
}

.info-card p {
    line-height: 1.7;
}

.section-title {
    margin-top: 35px;
    margin-bottom: 22px;
}

/* Home button */
div.stButton > button {
    min-height: 48px;
    font-size: 15px;
    letter-spacing: 0.2px;
}

/* -------- RESPONSIVE LAYOUT -------- */

@media (max-width: 768px) {
    .hero {
        padding: 28px 22px;
        border-radius: 17px;
    }

    .hero h1 {
        font-size: 28px;
    }

    .info-card {
        min-height: auto;
        margin-bottom: 12px;
    }

    .section-title {
        font-size: 21px;
    }
}

/* -------- ABOUT PAGE DESIGN -------- */

.about-intro {
    background: rgba(255,255,255,0.9);
    border: 1px solid #d9eadd;
    padding: 25px;
    border-radius: 18px;
    line-height: 1.8;
    box-shadow: 0 5px 18px rgba(20,70,40,0.05);
}

.about-card {
    background: linear-gradient(145deg, #ffffff, #f1faf4);
    border: 1px solid #d9eadd;
    border-radius: 17px;
    padding: 22px;
    min-height: 155px;
    box-shadow: 0 5px 18px rgba(20,70,40,0.05);
    transition: 0.3s ease;
}

.about-card:hover {
    transform: translateY(-5px);
    border-color: #26945c;
    box-shadow: 0 12px 25px rgba(20,90,55,0.10);
}

.about-card h3 {
    color: #185b39;
    font-size: 18px;
}

.about-card p {
    color: #64776b;
    line-height: 1.7;
    font-size: 14px;
}

.tech-card {
    background: white;
    border: 1px solid #d9eadd;
    border-radius: 13px;
    padding: 18px;
    text-align: center;
    color: #185b39;
    font-weight: 700;
    box-shadow: 0 4px 12px rgba(20,70,40,0.04);
}

/* -------- CONTACT PAGE DESIGN -------- */

.contact-card {
    background: linear-gradient(145deg, #ffffff, #f1faf4);
    border: 1px solid #d9eadd;
    border-radius: 18px;
    padding: 25px;
    min-height: 155px;
    box-shadow: 0 5px 18px rgba(20,70,40,0.06);
    transition: 0.3s ease;
}

.contact-card:hover {
    transform: translateY(-5px);
    border-color: #26945c;
    box-shadow: 0 12px 25px rgba(20,90,55,0.10);
}

.contact-card h3 {
    color: #185b39;
    font-size: 19px;
}

.contact-card p {
    color: #64776b;
    line-height: 1.7;
    font-size: 14px;
}

.contact-info {
    background: linear-gradient(120deg, #103d2b, #237a4e);
    color: white;
    padding: 28px;
    border-radius: 20px;
    margin-top: 25px;
}

.contact-info h3 {
    color: white;
}


</style>
""", unsafe_allow_html=True)


# ---------------- NAVIGATION ----------------

if "main_navigation" not in st.session_state:
    st.session_state.main_navigation = "Home"

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None


def go_to_prediction():
    st.session_state.main_navigation = "Crop Prediction"


with st.sidebar:

    st.markdown("""
    <div style="padding:15px 5px 25px;">
        <h1 style="font-size:30px;">🌱 AgriNexa</h1>
        <p style="color:#d1ead9;">Smart Agriculture Platform</p>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        ["Home", "Crop Prediction", "AI Assistant", "About Us", "Contact"],
        key="main_navigation"
    )

    st.markdown("---")
    st.caption("Smart insights for Indian agriculture")


# ---------------- HOME PAGE ----------------

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>🌾 Welcome to AgriNexa</h1>
        <p>Smart Indian Crop Production & Prediction Platform</p>
        <p>
            Explore agricultural insights and estimate crop production
            using machine learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">What You Can Explore</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="info-card">
            <h3>🌱 Smart Prediction</h3>
            <p>
                Estimate crop production using agricultural
                information and a trained machine learning model.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
            <h3>📊 Data Insights</h3>
            <p>
                Explore crop information and estimated production
                through clear visualizations.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="info-card">
            <h3>🇮🇳 Indian Agriculture</h3>
            <p>
                Explore available Indian states, districts,
                seasons and crop categories.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Navigate to Crop Prediction
    st.button(
        "Start Crop Prediction →",
        key="home_start_prediction",
        on_click=go_to_prediction
    )


# ---------------- CROP PREDICTION ----------------

elif page == "Crop Prediction":

    st.markdown("""
    <div class="hero">
        <h1>🌿 Crop Production Predictor</h1>
        <p>Enter agricultural details to estimate crop production.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Enter Agricultural Details</div>',
        unsafe_allow_html=True
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            state = st.selectbox(
                "📍 State Name",
                encoders["State_Name"].classes_
            )

            district = st.selectbox(
                "🏙️ District Name",
                encoders["District_Name"].classes_
            )

            crop_year = st.number_input(
                "📅 Crop Year",
                min_value=1997,
                max_value=2030,
                value=2020
            )

        with col2:

            season = st.selectbox(
                "🌦️ Season",
                encoders["Season"].classes_
            )

            crop = st.selectbox(
                "🌾 Crop Name",
                encoders["Crop"].classes_
            )

            area = st.number_input(
                "🌍 Cultivated Area",
                min_value=0.0,
                value=100.0
            )

        submitted = st.form_submit_button(
            "🌱 Predict Production"
        )

    # ---------------- MODEL PREDICTION ----------------

    if submitted:

        try:

            input_data = pd.DataFrame([{
                "State_Name": encoders["State_Name"].transform([state])[0],
                "District_Name": encoders["District_Name"].transform([district])[0],
                "Crop_Year": crop_year,
                "Season": encoders["Season"].transform([season])[0],
                "Crop": encoders["Crop"].transform([crop])[0],
                "Area": area
            }])

            log_prediction = model.predict(input_data)

            prediction = np.expm1(log_prediction[0])

            if not np.isfinite(prediction):
                raise ValueError("Invalid prediction value")

            st.session_state.prediction_result = {
                "prediction": float(prediction),
                "state": state,
                "district": district,
                "crop": crop,
                "season": season,
                "year": int(crop_year),
                "area": float(area)
            }

        except ValueError as error:
            st.error(f"Prediction error: {error}")

    # ---------------- RESULT DASHBOARD ----------------

    result = st.session_state.prediction_result

    if result is not None:

        prediction = result["prediction"]

        st.markdown(f"""
        <div class="result-card">
            <h2>🌾 Estimated Crop Production</h2>
            <h1>{prediction:,.2f}</h1>
            <p>Based on your selected agricultural details</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("## 📊 Prediction Analytics")

        # Main Metrics

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Estimated Production",
            f"{prediction:,.2f}"
        )

        m2.metric(
            "Cultivated Area",
            f"{result['area']:,.2f}"
        )

        m3.metric(
            "Crop Year",
            result["year"]
        )

        # Estimated Production Chart

        st.markdown("### 🌾 Estimated Production Chart")

        chart_data = pd.DataFrame({
            "Crop": [result["crop"]],
            "Estimated Production": [float(prediction)]
        })

        st.bar_chart(
            chart_data.set_index("Crop"),
            color="#26945c",
            height=350
        )

        st.caption(
            "The chart displays the model's estimated production "
            "for the selected crop. It is not a historical trend."
        )

        # Agricultural Summary

        st.markdown("### 📋 Agricultural Summary")

        summary = pd.DataFrame({
            "Parameter": [
                "State",
                "District",
                "Crop",
                "Season",
                "Crop Year",
                "Cultivated Area"
            ],

            "Selected Value": [
                result["state"],
                result["district"],
                result["crop"],
                result["season"],
                result["year"],
                f"{result['area']:,.2f}"
            ]
        })

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "This is a machine learning-based estimate, "
            "not a guaranteed actual production value."
        )


# ---------------- AI ASSISTANT ----------------



elif page == "AI Assistant":

    st.markdown("""
    <div class="hero">
        <h1>🤖 AgriNexa AI Assistant</h1>
        <p>Your intelligent guide to the AgriNexa platform.</p>
        <p>Ask questions about crop prediction, machine learning,
        agricultural data and how to use this platform.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 💬 Chat with AgriNexa")
    st.write("Your AI-powered assistant for understanding AgriNexa.")

    if "agri_chat_history" not in st.session_state:
        st.session_state.agri_chat_history = []

    # Display previous messages
    for message in st.session_state.agri_chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Suggested questions
    st.markdown("### 🌱 Explore AgriNexa")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🌾 How does crop prediction work?", use_container_width=True):
            st.session_state.pending_question = "How does crop prediction work?"

        if st.button("🤖 Which machine learning model is used?", use_container_width=True):
            st.session_state.pending_question = "Which machine learning model is used?"

    with col2:
        if st.button("💻 Which technologies are used?", use_container_width=True):
            st.session_state.pending_question = "Which technologies are used?"

        if st.button("📊 How do I understand prediction results?", use_container_width=True):
            st.session_state.pending_question = "How do I understand prediction results?"

    # Chat input
    typed_question = st.chat_input("Ask AgriNexa anything...")

    user_question = st.session_state.pop(
        "pending_question", None
    ) or typed_question

    if user_question:

        st.session_state.agri_chat_history.append({
            "role": "user",
            "content": user_question
        })

        with st.chat_message("user"):
            st.markdown(user_question)

        try:
            client = genai.Client(
                api_key=st.secrets["GEMINI_API_KEY"]
            )

            system_message = """
            You are AgriNexa AI Assistant.

            AgriNexa is a Smart Indian Crop Production
            Estimation Platform.

            Technologies used:
            Python, Pandas, NumPy, Scikit-learn,
            Joblib and Streamlit.

            The platform accepts:
            State, District, Crop Year, Season,
            Crop and Cultivated Area.

            It uses a trained machine learning model
            to estimate crop production.

            Predictions are estimates, not guaranteed
            actual production values.

            Answer clearly and politely.
            Prioritize AgriNexa-related questions.
            Never invent project features or results.
            """

            conversation = []

            for message in st.session_state.agri_chat_history:
                role = "user" if message["role"] == "user" else "model"

                conversation.append({
                    "role": role,
                    "parts": [{"text": message["content"]}]
                })

            with st.chat_message("assistant"):
                with st.spinner("AgriNexa is thinking..."):

                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=conversation,
                        config={
                            "system_instruction": system_message
                        }
                    )

                    answer = response.text

                    st.markdown(answer)

            st.session_state.agri_chat_history.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:
            st.error(
                f"Gemini connection error: {type(e).__name__}: {e}"
            )

    st.markdown("---")

    if st.button("🗑️ Clear Chat", key="clear_agri_chat"):
        st.session_state.agri_chat_history = []
        st.rerun()

    st.caption("🌱 Powered by AgriNexa AI")


# ---------------- ABOUT US ----------------


    

elif page == "About Us":

    st.markdown("""
    <div class="hero">
        <h1>🌱 About AgriNexa</h1>
        <p>Bringing technology and agriculture together.</p>
        <p>
            A smarter approach to understanding Indian crop production
            through machine learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 🌿 Our Platform")

    st.markdown("""
    <div class="about-intro">
        <p>
        <b>AgriNexa</b> is a Smart Indian Crop Production Estimation
        Platform developed using Python, Machine Learning and Streamlit.
        </p>
        <p>
        The platform uses agricultural information such as State,
        District, Crop Year, Season, Crop and Cultivated Area
        to estimate crop production.
        </p>
        <p>
        Our goal is to demonstrate how machine learning can
        support agricultural data analysis and production estimation.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 🎯 What AgriNexa Offers")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="about-card">
            <h3>🌾 Crop Estimation</h3>
            <p>Estimate crop production using a trained machine learning model.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="about-card">
            <h3>📊 Data Visualization</h3>
            <p>Present prediction results through charts and organized summaries.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="about-card">
            <h3>🇮🇳 Indian Agriculture</h3>
            <p>Work with agricultural information from Indian states and districts.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## 💻 Technologies Used")

    tech1, tech2, tech3, tech4, tech5 = st.columns(5)

    technologies = [
        ("🐍", "Python"),
        ("📊", "Pandas"),
        ("🔢", "NumPy"),
        ("🤖", "Scikit-learn"),
        ("🌐", "Streamlit")
    ]

    for column, (emoji, technology) in zip(
        [tech1, tech2, tech3, tech4, tech5],
        technologies
    ):
        with column:
            st.markdown(
                f'<div class="tech-card">{emoji}<br>{technology}</div>',
                unsafe_allow_html=True
            )

    st.markdown("## ⚙️ How It Works")

    st.markdown("""
    <div class="about-intro">
        <b>01 — Input Details</b>
        <p>Enter the required agricultural information.</p>
        <b>02 — Machine Learning</b>
        <p>The trained model processes the selected information.</p>
        <b>03 — Prediction</b>
        <p>AgriNexa displays the estimated crop production.</p>
        <b>04 — Analytics</b>
        <p>View the result through metrics, charts and summaries.</p>
    </div>
    """, unsafe_allow_html=True)




# ---------------- CONTACT ----------------

elif page == "Contact":

    st.markdown("""
    <div class="hero">
        <h1>📩 Contact AgriNexa</h1>
        <p>Let's connect through technology and agriculture.</p>
        <p>
            Thank you for exploring our Smart Indian Crop
            Production & Prediction Platform.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 🤝 Get in Touch")

    st.write(
        "Have feedback, suggestions or ideas about AgriNexa? "
        "Your feedback can help improve this project."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="contact-card">
            <h3>🌱 Project</h3>
            <p>AgriNexa</p>
            <p>Smart Crop Production Estimation</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="contact-card">
            <h3>💻 Technology</h3>
            <p>Python, Machine Learning, Pandas,
            NumPy and Streamlit.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="contact-card">
            <h3>🇮🇳 Domain</h3>
            <p>Indian Agriculture</p>
            <p>Crop Production Estimation</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="contact-info">
        <h3>🌾 About This Project</h3>
        <p>
        AgriNexa demonstrates how machine learning can
        be applied to agricultural data to estimate
        crop production using selected input details.
        </p>
        <p>
        Built with Python, Scikit-learn and Streamlit.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## 🚀 Project Highlights")

    st.markdown("""
    - Machine learning-based crop production estimation.
    - Interactive agricultural input form.
    - Prediction analytics and visualizations.
    - Clean and responsive Streamlit interface.
    """)


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    🌱 AgriNexa | Smart Indian Crop Production Platform
    <br>
    Built with Python, Machine Learning & Streamlit
</div>
""", unsafe_allow_html=True)
