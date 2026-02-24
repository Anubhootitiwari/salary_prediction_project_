import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from model import train_model
from auth import login
from sklearn.metrics import r2_score
import time

# PDF Libraries
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch

st.set_page_config(page_title="Salary Prediction System", layout="wide")

# Session State
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:
    login()
else:

    
    # ================= MODERN LIGHT UI CSS =================
    st.markdown("""
        <style>
        /* Top white bar fix aur layout padding */
        header {visibility: hidden;}
        .main .block-container {padding-top: 2rem;}

        /* Overall background - Soft Grey/White */
        .stApp {
            background-color: #f8f9fa;
            color: #212529;
        }
        
        /* Sidebar styling - Professional Blue-Grey */
        [data-testid="stSidebar"] {
            background-color: #ffffff;
            border-right: 1px solid #e0e0e0;
        }

        /* Metrics/Cards styling - Clean White with Shadow */
        div[data-testid="metric-container"] {
            background-color: #ffffff;
            border: 1px solid #e0e0e0;
            padding: 20px;
            border-radius: 12px;
            box-shadow: 0px 4px 6px rgba(0, 0, 0, 0.05);
        }
        
        /* Text styling */
        h1, h2, h3 {
            color: #1e3a8a !important; /* Deep Blue for headings */
        }

        /* Button styling - Vibrant Blue */
        .stButton>button {
            background-color: #2563eb;
            color: white;
            border-radius: 10px;
            border: none;
            font-weight: 600;
            transition: 0.3s;
        }
        .stButton>button:hover {
            background-color: #1d4ed8;
            box-shadow: 0px 4px 10px rgba(37, 99, 235, 0.2);
        }

        /* Radio Button / Navigation text */
        .st-emotion-cache-6qob1r {
            color: #212529 !important;
        }
        </style>
    """, unsafe_allow_html=True)

    # Sidebar
    st.sidebar.title(" Navigation")
    
    menu = st.sidebar.radio(
    "Go to", 
    [" Dashboard", " Salary Predictor", " Skill Gap Analyzer", " Market Insights", " Model Performance", " Logout"],
    key="navigation_menu"  
     )

    model, df, le_edu, le_skill, le_loc = train_model()

    # ================= DASHBOARD =================
    if menu == " Dashboard":

        st.title(" Career Growth Dashboard")

        col1, col2, col3 = st.columns(3)
        col1.metric(" Average Salary", f"₹ {int(df['Salary'].mean())}")
        col2.metric(" Highest Salary", f"₹ {int(df['Salary'].max())}")
        col3.metric(" Total Records", len(df))

        fig = px.histogram(df, x="Salary", title="Salary Distribution")
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    # ================= SALARY PREDICTOR =================
    elif menu == " Salary Predictor":

        st.markdown("##  Smart Salary Predictor")
        st.write("Fill your details and get AI-powered salary insights 🚀")

        col1, col2 = st.columns(2)

        with col1:
            exp = st.slider("Experience (Years)", 0, 15, 2)
            edu = st.selectbox("Education Level", le_edu.classes_)
            skill = st.selectbox("Primary Skill", le_skill.classes_)
            loc = st.selectbox("Location", le_loc.classes_)

        with col2:
            st.info(" AI/ML & Data Science skills show higher growth.")

        if st.button(" Predict Salary"):

            # Progress Animation
            progress = st.progress(0)
            for i in range(100):
                time.sleep(0.01)
                progress.progress(i + 1)

            # Encode Inputs
            edu_val = le_edu.transform([edu])[0]
            skill_val = le_skill.transform([skill])[0]
            loc_val = le_loc.transform([loc])[0]

            input_data = [[exp, edu_val, skill_val, loc_val]]
            prediction = model.predict(input_data)[0]

            lower = prediction * 0.9
            upper = prediction * 1.1

            st.success(f" Estimated Salary: ₹ {int(prediction)}")
            st.info(f" Expected Range: ₹ {int(lower)} - ₹ {int(upper)}")

            # ================= GAUGE CHART =================
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prediction,
                title={'text': "Predicted Salary"},
                gauge={
                    'axis': {'range': [0, df["Salary"].max()*1.2]},
                    'bar': {'color': "green"},
                }
            ))

            st.plotly_chart(fig_gauge, use_container_width=True)

            # ================= SALARY COMPARISON =================
            avg_salary = df["Salary"].mean()

            comparison_df = pd.DataFrame({
                "Category": ["Your Prediction", "Market Average"],
                "Salary": [prediction, avg_salary]
            })

            fig = px.bar(
                comparison_df,
                x="Category",
                y="Salary",
                text="Salary",
                title="Your Salary vs Market Average"
            )

            fig.update_layout(template="plotly_dark")
            st.plotly_chart(fig, use_container_width=True)

            # ================= EXPERIENCE TREND =================
            fig2 = px.scatter(
                df,
                x="Experience",
                y="Salary",
                title="Experience vs Salary Trend",
                opacity=0.6
            )

            fig2.add_scatter(
                x=[exp],
                y=[prediction],
                mode="markers",
                marker=dict(size=15),
                name="Your Position"
            )

            fig2.update_layout(template="plotly_dark")
            st.plotly_chart(fig2, use_container_width=True)

            # ================= 5 YEAR PROJECTION =================
            growth_rate = 0.08
            years = [1, 2, 3, 4, 5]
            future_salary = [prediction * ((1 + growth_rate) ** y) for y in years]

            projection_df = pd.DataFrame({
                "Year": years,
                "Projected Salary": future_salary
            })

            fig_projection = px.line(
                projection_df,
                x="Year",
                y="Projected Salary",
                markers=True,
                title="5-Year Salary Growth Projection"
            )

            fig_projection.update_layout(template="plotly_dark")
            st.plotly_chart(fig_projection, use_container_width=True)

            # ================= SKILL RANKING =================
            skill_avg = df.groupby("Skills")["Salary"].mean().sort_values(ascending=False)
            st.subheader(" High Paying Skills Ranking")
            st.bar_chart(skill_avg)

            # ================= PDF REPORT =================
            def create_pdf():
                file_path = "salary_report.pdf"
                doc = SimpleDocTemplate(file_path)
                elements = []
                styles = getSampleStyleSheet()

                elements.append(Paragraph("Salary Prediction Report", styles["Heading1"]))
                elements.append(Spacer(1, 0.3 * inch))
                elements.append(Paragraph(f"Experience: {exp} Years", styles["Normal"]))
                elements.append(Paragraph(f"Education: {edu}", styles["Normal"]))
                elements.append(Paragraph(f"Skill: {skill}", styles["Normal"]))
                elements.append(Paragraph(f"Location: {loc}", styles["Normal"]))
                elements.append(Spacer(1, 0.3 * inch))
                elements.append(Paragraph(f"Predicted Salary: ₹ {int(prediction)}", styles["Normal"]))

                doc.build(elements)
                return file_path

            pdf_file = create_pdf()

            with open(pdf_file, "rb") as f:
                st.download_button(
                    label=" Download Salary Report",
                    data=f,
                    file_name="Salary_Report.pdf",
                    mime="application/pdf"
                )

    # ================= SKILL GAP =================
    elif menu == " Skill Gap Analyzer":

        st.title(" Skill Gap Analyzer")
        skill_salary = df.groupby("Skills")["Salary"].mean().sort_values(ascending=False)
        st.bar_chart(skill_salary)

    # ================= MARKET INSIGHTS =================
    elif menu == " Market Insights":

        st.title(" Market Insights")
        fig = px.scatter(
            df,
            x="Experience",
            y="Salary",
            color="Education_Level",
            title="Experience vs Salary"
        )
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    # ================= MODEL PERFORMANCE =================
    # ================= MODEL PERFORMANCE =================
    elif menu == " Model Performance":

        st.title(" Model Performance")

        
        features = ['Experience', 'Education_Level', 'Skills', 'Location']
        X = df[features] 
        y = df["Salary"]
    
        y_pred = model.predict(X)

        score = r2_score(y, y_pred)
        st.metric("R² Score", round(score, 2))
    
    # ================= LOGOUT =================
    elif menu == " Logout":
        st.session_state.logged_in = False
        st.rerun()
