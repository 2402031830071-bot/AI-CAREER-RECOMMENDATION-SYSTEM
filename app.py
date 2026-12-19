"""AI-Based Career Recommendation System

A Streamlit app that recommends careers using a Random Forest classifier
trained on student skill / interest profiles.

Run with:  streamlit run app.py
"""
import os

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_FILE = "career_dataset.csv"
SKILLS = ["Math", "Programming", "Biology", "Creativity",
          "Communication", "Leadership", "Problem_Solving"]
CATEGORICAL = ["Interest_Area", "Education", "Work_Style"]

CAREER_INFO = {
    "Data Scientist": ("Analyse data and build ML models to drive decisions.",
                       "Python, statistics, machine learning, SQL"),
    "Software Developer": ("Design, build and maintain software applications.",
                           "Programming, algorithms, system design, Git"),
    "Doctor": ("Diagnose and treat patients in clinical settings.",
               "Biology, empathy, communication, MBBS / medical degree"),
    "Business Manager": ("Lead teams and run business operations and strategy.",
                         "Leadership, communication, finance, planning"),
    "Graphic Designer": ("Create visual designs for brands, products and media.",
                         "Creativity, Figma / Adobe tools, typography"),
    "Teacher": ("Educate and mentor students in schools or colleges.",
                "Communication, subject expertise, patience"),
    "Research Scientist": ("Run experiments and publish new scientific knowledge.",
                           "Research methods, math, domain depth, writing"),
    "Marketing Specialist": ("Promote products through campaigns and content.",
                             "Creativity, communication, analytics, social media"),
}


# --------------------------------------------------------------------------
# Data + model
# --------------------------------------------------------------------------
@st.cache_data
def load_data():
    if not os.path.exists(DATA_FILE):
        import generate_dataset
        generate_dataset.main()
    return pd.read_csv(DATA_FILE)


@st.cache_resource
def train_model(df):
    X = df[SKILLS + CATEGORICAL]
    y = df["Career"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)],
        remainder="passthrough")
    model = Pipeline([
        ("pre", pre),
        ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
    ])
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, acc


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
st.set_page_config(page_title="AI Career Recommender", page_icon="🎯", layout="wide")
st.title("🎯 AI-Based Career Recommendation System")
st.caption("Tell us about your skills and interests. The model suggests the best-fit careers.")

df = load_data()
model, accuracy = train_model(df)

with st.sidebar:
    st.header("Your Profile")
    st.subheader("Skills (1 = low, 10 = high)")
    skill_values = {s: st.slider(s.replace("_", " "), 1, 10, 5) for s in SKILLS}
    st.subheader("Preferences")
    interest = st.selectbox("Main interest area", sorted(df["Interest_Area"].unique()))
    education = st.selectbox("Education level", ["Bachelors", "Masters", "PhD"])
    work_style = st.selectbox("Preferred work style", ["Solo", "Team", "Mixed"])
    go = st.button("Recommend Careers", type="primary", use_container_width=True)
    st.markdown("---")
    st.metric("Model accuracy (test set)", f"{accuracy:.1%}")

tab_rec, tab_data, tab_about = st.tabs(["Recommendations", "Dataset Explorer", "About"])

with tab_rec:
    if not go:
        st.info("Set your profile in the sidebar and click **Recommend Careers**.")
    else:
        user = pd.DataFrame([{**skill_values, "Interest_Area": interest,
                              "Education": education, "Work_Style": work_style}])
        proba = model.predict_proba(user[SKILLS + CATEGORICAL])[0]
        classes = model.classes_
        order = np.argsort(proba)[::-1]

        best = classes[order[0]]
        st.success(f"Top recommendation: **{best}** ({proba[order[0]]:.0%} match)")

        cols = st.columns(3)
        for rank, col in enumerate(cols):
            career = classes[order[rank]]
            desc, skills_needed = CAREER_INFO[career]
            with col:
                st.subheader(f"#{rank + 1} {career}")
                st.progress(float(proba[order[rank]]))
                st.write(f"**Match:** {proba[order[rank]]:.0%}")
                st.write(desc)
                st.caption(f"Key skills: {skills_needed}")

        left, right = st.columns(2)
        with left:
            chart_df = pd.DataFrame({"Career": classes, "Match": proba}).sort_values("Match")
            fig = px.bar(chart_df, x="Match", y="Career", orientation="h",
                         title="Match score for every career",
                         color="Match", color_continuous_scale="Blues")
            fig.update_layout(xaxis_tickformat=".0%", coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        with right:
            avg = df[df["Career"] == best][SKILLS].mean()
            radar = pd.DataFrame({
                "Skill": [s.replace("_", " ") for s in SKILLS] * 2,
                "Score": list(skill_values.values()) + list(avg.values),
                "Who": ["You"] * len(SKILLS) + [f"Typical {best}"] * len(SKILLS),
            })
            fig2 = px.line_polar(radar, r="Score", theta="Skill", color="Who",
                                 line_close=True, range_r=[0, 10],
                                 title=f"Your skills vs typical {best}")
            st.plotly_chart(fig2, use_container_width=True)

        gaps = (avg - pd.Series(skill_values)).sort_values(ascending=False)
        gaps = gaps[gaps > 1]
        if len(gaps):
            st.warning("Skills to improve for **" + best + "**: " +
                       ", ".join(g.replace("_", " ") for g in gaps.index[:3]))

with tab_data:
    st.write(f"Training data: **{len(df)}** student profiles, "
             f"**{df['Career'].nunique()}** careers.")
    st.dataframe(df.head(50), use_container_width=True)
    counts = df["Career"].value_counts().reset_index()
    counts.columns = ["Career", "Count"]
    st.plotly_chart(px.bar(counts, x="Career", y="Count", title="Careers in dataset"),
                    use_container_width=True)

with tab_about:
    st.markdown("""
**How it works**
1. A dataset of student profiles (7 skill scores, interest area, education, work style) is labelled with a career.
2. Categorical inputs are one-hot encoded; a **Random Forest** classifier is trained on 80% of the data.
3. For your profile the model outputs a probability for each career. The top 3 are shown.

**Tech:** Python, Pandas, NumPy, Scikit-learn, Plotly, Streamlit.

*Note: the dataset is synthetic and for educational use. Real career choices should also consider
personal circumstances and professional counselling.*
""")
