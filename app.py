import streamlit as st

from src.data_loader import load_all_data
from src.profile_processor import (
    EDUCATION_LEVELS,
    process_student_profile,
)
from src.skill_matcher import build_skill_lookup
from src.recommendation_engine import recommend_careers


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="SkillMap AI 2.0",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# 2. DESIGN SYSTEM
# ==================================================

st.markdown(
    """
    <style>
    .stApp {
        background: #080F1F;
        color: #E2E8F0;
    }

    [data-testid="stHeader"] {
        background: rgba(8, 15, 31, 0.95);
    }

    [data-testid="stSidebar"] {
        background: #0D1729;
        border-right: 1px solid #20304B;
    }

    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        color: #F1F5F9 !important;
    }

    p, label, li {
        color: #C0CDDF;
    }

    .hero {
        background: linear-gradient(
            125deg,
            #102344,
            #101C35 55%,
            #102B4C
        );
        border: 1px solid #24466F;
        border-radius: 20px;
        padding: 30px;
        margin-bottom: 24px;
    }

    .eyebrow {
        color: #60A5FA;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .hero-title {
        color: #F8FAFC;
        font-size: clamp(30px, 4vw, 44px);
        font-weight: 750;
        line-height: 1.15;
        margin: 12px 0;
    }

    .hero-description {
        color: #B5C6DD;
        font-size: 16px;
        line-height: 1.7;
        max-width: 760px;
    }

    [data-testid="stMetric"] {
        background: #0D1729;
        border: 1px solid #20304B;
        border-radius: 14px;
        padding: 16px;
    }

    [data-testid="stMetricValue"] {
        color: #60A5FA !important;
    }

    .stButton > button,
    .stFormSubmitButton > button {
        background: #2563EB;
        color: white;
        border: 1px solid #3B82F6;
        border-radius: 10px;
        min-height: 44px;
        font-weight: 650;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: #1D4ED8;
        color: white;
    }

    .stTextInput input,
    .stTextArea textarea,
    [data-baseweb="select"] > div {
        background: #101C30 !important;
        color: #E2E8F0 !important;
        border-color: #2B3E5C !important;
    }

    [data-testid="stExpander"] {
        background: #0D1729;
        border: 1px solid #20304B;
        border-radius: 12px;
    }

    .tag {
        display: inline-block;
        background: #142947;
        color: #93C5FD;
        border: 1px solid #24466F;
        border-radius: 7px;
        padding: 5px 9px;
        margin: 3px 4px 3px 0;
        font-size: 12px;
    }

    .muted {
        color: #91A4BF;
        font-size: 13px;
        line-height: 1.6;
    }

    hr {
        border-color: #20304B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# 3. LOAD PROJECT DATA
# ==================================================

@st.cache_data
def get_project_data():
    return load_all_data()


try:
    project_data = get_project_data()

    careers = project_data["careers"]
    skills = project_data["skills"]
    aliases = project_data["aliases"]

    skill_lookup = build_skill_lookup(
        skills,
        aliases,
    )

except Exception as error:
    st.error(
        "SkillMap could not load its datasets. "
        "Please check the data files in the repository."
    )
    st.exception(error)
    st.stop()


# ==================================================
# 4. SIDEBAR
# ==================================================

with st.sidebar:
    st.markdown("## 🧭 SkillMap AI")
    st.caption("Version 2.0 | Career Intelligence")

    st.divider()

    st.markdown("### Your workspace")
    st.write("01  Student profile")
    st.write("02  Career recommendations")
    st.write("03  Skill-gap analysis")
    st.write("04  Learning resources")

    st.divider()

    st.metric("Career profiles", len(careers))
    st.metric("Skills in taxonomy", len(skills))

    st.caption(
        "An exploratory career intelligence platform "
        "for students."
    )


# ==================================================
# 5. HERO SECTION
# ==================================================

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">
            STUDENT CAREER INTELLIGENCE
        </div>

        <div class="hero-title">
            Your skills. Your interests.<br>
            Your next direction.
        </div>

        <div class="hero-description">
            Explore career paths that connect with your
            interests and current skills. Discover what
            you already know, what you could learn next,
            and where to begin.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# 6. STUDENT PROFILE FORM
# ==================================================

st.markdown("## Build your student profile")

st.write(
    "Tell us a little about yourself. "
    "You do not need to know your future career yet."
)

career_options = [
    "Not sure yet"
] + sorted(
    careers["career_title"].unique().tolist()
)

with st.form("student_profile_form"):

    left, right = st.columns(2)

    with left:
        education = st.selectbox(
            "Education level",
            EDUCATION_LEVELS,
        )

        career_goal = st.selectbox(
            "Career goal (optional)",
            career_options,
        )

    with right:
        interests = st.text_area(
            "Your interests",
            placeholder=(
                "Example: artificial intelligence, "
                "problem-solving, psychology, business"
            ),
            help="Separate multiple interests with commas.",
            height=110,
        )

        current_skills = st.text_area(
            "Your current skills",
            placeholder=(
                "Example: Python, communication, "
                "data analysis, teamwork"
            ),
            help="Separate multiple skills with commas.",
            height=110,
        )

    st.caption(
        "You can leave your career goal blank by selecting "
        "'Not sure yet'. Enter at least one interest or skill."
    )

    submitted = st.form_submit_button(
        "Generate my career map",
        use_container_width=True,
    )


# ==================================================
# 7. PROCESS PROFILE AND GENERATE RESULTS
# ==================================================

if submitted:

    try:
        student_profile = process_student_profile(
            education=education,
            career_goal=career_goal,
            interests=interests,
            current_skills=current_skills,
        )

        recommendations = recommend_careers(
            student_profile=student_profile,
            careers=careers,
            skill_lookup=skill_lookup,
            top_n=5,
        )

        st.session_state["student_profile"] = student_profile
        st.session_state["recommendations"] = recommendations

        st.success(
            "Your career map has been generated!"
        )

    except ValueError as error:
        st.warning(str(error))

    except Exception as error:
        st.error(
            "Something went wrong while generating "
            "your career recommendations."
        )
        st.exception(error)


# ==================================================
# 8. DISPLAY RECOMMENDATIONS
# ==================================================

if "recommendations" in st.session_state:

    recommendations = st.session_state["recommendations"]
    student_profile = st.session_state["student_profile"]

    st.divider()

    st.markdown("## Your career intelligence report")

    if not recommendations:
        st.warning(
            "No recommendations were generated. "
            "Try adding more profile information."
        )
    else:
        first_result = recommendations[0]

        completeness = first_result["profile_completeness"]

        metric1, metric2, metric3 = st.columns(3)

        with metric1:
            st.metric(
                "Careers compared",
                len(careers),
            )

        with metric2:
            st.metric(
                "Recommendations",
                len(recommendations),
            )

        with metric3:
            st.metric(
                "Profile completeness",
                f"{completeness:.2f}%",
            )

        st.progress(
            completeness / 100,
        )

        st.caption(
            "Completeness measures how many of the three "
            "profile dimensions you supplied: interests, "
            "skills and career preference. It does not "
            "measure the accuracy of your information."
        )

        st.markdown("### Your profile summary")

        summary1, summary2 = st.columns(2)

        with summary1:
            st.write(
                f"**Education:** {student_profile['education']}"
            )

            st.write(
                "**Career goal:** "
                + (
                    student_profile["career_goal"]
                    or "Not decided yet"
                )
            )

        with summary2:
            st.write(
                "**Interests:** "
                + (
                    ", ".join(student_profile["interests"])
                    or "Not supplied"
                )
            )

            st.write(
                "**Current skills:** "
                + (
                    ", ".join(student_profile["current_skills"])
                    or "Not supplied"
                )
            )

        st.divider()

        st.markdown("### Recommended career paths")

        for rank, result in enumerate(
            recommendations,
            start=1,
        ):

            with st.container(border=True):

                title_col, score_col = st.columns([3, 1])

                with title_col:
                    st.markdown(
                        f"### {rank:02d}. {result['career_title']}"
                    )

                with score_col:
                    st.metric(
                        "Alignment score",
                        f"{result['score']:.1f}%",
                    )

                st.write(result["description"])

                st.progress(
                    max(
                        0.0,
                        min(1.0, result["score"] / 100),
                    )
                )

                st.caption(
                    "Profile-to-career alignment score. "
                    "This is not a hiring probability, "
                    "employment prediction or measure "
                    "of guaranteed career suitability."
                )

                with st.expander(
                    "Explore this career recommendation"
                ):

                    st.markdown("#### Why this career appeared")

                    for reason in result["explanation"]:
                        st.write(f"- {reason}")

                    st.markdown("#### Score breakdown")

                    score_data = {
                        "Interests": result["interest_score"],
                        "Skill coverage": result["skill_coverage"],
                        "Career preference": result["preference_alignment"],
                    }

                    for label, value in score_data.items():
                        st.write(f"**{label}:** {value:.1f}%")

                    st.markdown("#### Applied scoring weights")

                    weights = result["applied_weights"]

                    weight_labels = {
                        "interest": "Interests",
                        "skills": "Skills",
                        "preference": "Career preference",
                    }

                    for key, label in weight_labels.items():
                        st.write(
                            f"{label}: {weights[key]:.2f}%"
                        )

                    st.caption(
                        "Weights are redistributed when a profile "
                        "dimension is not supplied."
                    )

                    st.markdown("#### Skills you already have")

                    matched = result["matched_skills"]

                    if matched:
                        st.write(", ".join(matched))
                    else:
                        st.info(
                            "No direct skill matches were detected. "
                            "This does not mean you lack potential."
                        )

                    st.markdown("#### Skills to develop")

                    missing = result["missing_skills"]

                    if missing:
                        st.write(", ".join(missing))
                    else:
                        st.success(
                            "All listed required skills matched "
                            "your current profile."
                        )

                    if result["proficiency_gaps"]:
                        st.markdown(
                            "#### Proficiency areas to strengthen"
                        )

                        for gap in result["proficiency_gaps"]:
                            st.write(
                                f"- {gap['skill']}"
                            )

                    if result["unrecognized_skills"]:
                        st.markdown(
                            "#### Skills we could not identify"
                        )

                        st.warning(
                            ", ".join(
                                result["unrecognized_skills"]
                            )
                        )

                    st.divider()

                    st.markdown("#### Beginner project ideas")

                    projects = result["beginner_projects"]

                    if projects:
                        for project in projects:
                            st.write(f"- {project}")
                    else:
                        st.write(
                            "No beginner projects listed yet."
                        )

                    st.markdown("#### Learning resources")

                    resources = result["learning_resources"]

                    if resources:
                        for resource in resources:
                            st.write(f"- {resource}")
                    else:
                        st.write(
                            "No learning resources listed yet."
                        )


# ==================================================
# 9. FOOTER
# ==================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:20px;">
        <strong>SkillMap AI 2.0</strong>
        <p class="muted">
            Career exploration through interests,
            skills and explainable recommendations.
        </p>
        <p class="muted">
            Built with Python, Streamlit, Pandas
            and scikit-learn.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)
