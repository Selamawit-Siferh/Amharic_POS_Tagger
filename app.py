
import streamlit as st
import pandas as pd
from predict import predict_text

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Amharic POS Tagger",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# PROFESSIONAL CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background-color: #F4F6FA;
    color: #172B45;
}

/* Main content width */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

/* Header */
.main-header {
    background: linear-gradient(115deg, #14243A, #244B73);
    padding: 30px 34px;
    border-radius: 14px;
    margin-bottom: 28px;
    color: white;
}

.main-header h1 {
    color: white;
    font-size: 32px;
    font-weight: 700;
    margin: 0;
    letter-spacing: -0.5px;
}

.main-header p {
    color: #D5E0EC;
    font-size: 14px;
    margin-top: 10px;
    margin-bottom: 0;
}

/* Section headings */
.section-title {
    font-size: 19px;
    font-weight: 700;
    color: #183153;
    margin-top: 20px;
    margin-bottom: 12px;
}

/* Metric cards */
.metric-card {
    background: #FFFFFF;
    border: 1px solid #E1E7EF;
    border-radius: 12px;
    padding: 20px;
    min-height: 105px;
    box-shadow: 0 2px 8px rgba(20, 36, 58, 0.035);
}

.metric-label {
    color: #6B7C91;
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.6px;
}

.metric-value {
    color: #183153;
    font-size: 28px;
    font-weight: 700;
    margin-top: 7px;
}

/* Information panel */
.info-panel {
    background: #EAF1F8;
    border-left: 4px solid #326DA8;
    border-radius: 7px;
    padding: 15px 18px;
    color: #29445F;
    font-size: 13px;
    line-height: 1.7;
}

/* Buttons */
.stButton > button {
    background: #245B91;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 24px;
    font-weight: 600;
    min-height: 44px;
}

.stButton > button:hover {
    background: #183F68;
    color: white;
    border: none;
}

/* Text area */
.stTextArea textarea {
    background-color: #FFFFFF;
    border: 1px solid #D5DEE9;
    border-radius: 9px;
    font-size: 17px;
    line-height: 1.8;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E3E8EF;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid #E1E7EF;
    border-radius: 9px;
}

/* Footer */
.footer {
    text-align: center;
    color: #8492A4;
    font-size: 12px;
    padding-top: 30px;
    border-top: 1px solid #E1E7EF;
    margin-top: 45px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="main-header">
    <h1>Amharic POS Tagger</h1>
    <p>
        NATURAL LANGUAGE PROCESSING |
        HIDDEN MARKOV MODEL |
        VITERBI DECODING
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## Application")

    st.markdown("---")

    st.markdown("### Model Information")

    st.write("**Architecture:** First-order HMM")
    st.write("**Decoder:** Viterbi Algorithm")
    st.write("**Language:** Amharic")
    st.write("**POS Categories:** 31")
    st.write("**Smoothing:** Add-alpha")
    st.write("**Alpha:** 0.1")
    st.write("**Rare-word threshold:** 1")
    st.write("**Unknown token:** `<UNK>`")

    st.markdown("---")

    st.markdown("### About")

    st.write(
        "This application predicts Part-of-Speech "
        "tags for Amharic text using a supervised "
        "statistical Hidden Markov Model."
    )

    st.markdown("---")

    


# --------------------------------------------------
# EXAMPLE TEXTS & SESSION STATE
# --------------------------------------------------

EXAMPLE_TEXTS = [
    "አዲስ አበባ የኢትዮጵያ ዋና ከተማ ነው።",
    "ፕሬዚዳንቱ በአዲስ አበባ ንግግር አደረጉ።",
    "መንግስት አዲስ የልማት ፕሮጀክት ጀመረ።",
    "ተማሪዎች ወደ ትምህርት ቤት ሄዱ።",
]

st.session_state.setdefault("amharic_input", "")
st.session_state.setdefault("run_example_prediction", False)


def select_example(example_text: str) -> None:
    """Populate the input text area with an example and trigger prediction."""
    st.session_state["amharic_input"] = example_text
    st.session_state["run_example_prediction"] = True


# --------------------------------------------------
# INPUT SECTION
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Text Analysis</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter an Amharic sentence or paragraph below, "
    "or click an example to analyze it automatically."
)

st.caption("Example Amharic texts (click to analyze):")
with st.container(horizontal=True):
    for idx, example_text in enumerate(EXAMPLE_TEXTS):
        st.button(
            example_text,
            key=f"example_button_{idx}",
            width="content",
            on_click=select_example,
            args=(example_text,),
        )

input_text = st.text_area(
    "Amharic text",
    height=170,
    placeholder="Type or paste your Amharic text here...",
    label_visibility="collapsed",
    key="amharic_input",
)

col1, col2 = st.columns([1, 5])

with col1:
    analyze_button = st.button(
        "Analyze Text",
        width="stretch",
        key="analyze_button",
    )

with col2:
    clear_button = st.button(
        "Clear Results",
        width="content",
        key="clear_button",
    )


# --------------------------------------------------
# CLEAR RESULTS
# --------------------------------------------------

if clear_button:
    st.session_state.pop("prediction_results", None)
    st.rerun()


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

should_analyze = analyze_button or st.session_state.pop(
    "run_example_prediction", False
)

if should_analyze:

    if not input_text.strip():

        st.warning("Please enter Amharic text before analysis.")

    else:

        try:

            with st.spinner("Analyzing text with the HMM model..."):

                results = predict_text(input_text)

                if not isinstance(results, pd.DataFrame):
                    raise TypeError(
                        "predict_text() must return a pandas DataFrame."
                    )

                required_columns = [
                    "Word",
                    "Predicted tag",
                    "Unknown"
                ]

                missing_columns = [
                    column for column in required_columns
                    if column not in results.columns
                ]

                if missing_columns:
                    raise ValueError(
                        "Missing prediction columns: "
                        + ", ".join(missing_columns)
                    )

                if results.empty:
                    raise ValueError(
                        "No words were found in the input text."
                    )

                st.session_state["prediction_results"] = results.copy()
                st.session_state["original_input"] = input_text

        except Exception as error:

            st.error(
                "Prediction failed. Please check the model "
                "and prediction function."
            )

            st.exception(error)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

if "prediction_results" in st.session_state:

    results = st.session_state["prediction_results"]

    st.markdown("---")

    st.markdown(
        '<div class="section-title">Prediction Overview</div>',
        unsafe_allow_html=True
    )

    total_words = len(results)

    total_tags = results["Predicted tag"].nunique()

    unknown_words = int(results["Unknown"].sum())

    known_words = total_words - unknown_words

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Total Words</div>
                <div class="metric-value">{total_words}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with metric2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">POS Categories</div>
                <div class="metric-value">{total_tags}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with metric3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Known Words</div>
                <div class="metric-value">{known_words}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with metric4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Unknown Words</div>
                <div class="metric-value">{unknown_words}</div>
            </div>
            """,
            unsafe_allow_html=True
        )


    # ----------------------------------------------
    # PREDICTION TABLE
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">Word-Level POS Predictions</div>',
        unsafe_allow_html=True
    )

    display_results = results.copy()

    display_results["Word Status"] = display_results[
        "Unknown"
    ].map({
        True: "Unknown",
        False: "Known"
    })

    st.dataframe(
        display_results[
            ["Word", "Predicted tag", "Word Status"]
        ],
        width="stretch",
        hide_index=True,
        alt="Word-level predicted Amharic POS tags and vocabulary status",
    )


    # ----------------------------------------------
    # POS TAG DISTRIBUTION
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">POS Tag Distribution</div>',
        unsafe_allow_html=True
    )

    tag_counts = (
        results["Predicted tag"]
        .value_counts()
        .rename_axis("POS Tag")
        .reset_index(name="Frequency")
    )

    chart_col, table_col = st.columns([3, 2])

    with chart_col:

        st.bar_chart(
            tag_counts.set_index("POS Tag")["Frequency"],
            width="stretch",
            alt="Frequency distribution of predicted Amharic POS tags",
        )

    with table_col:

        st.dataframe(
            tag_counts,
            width="stretch",
            hide_index=True,
            alt="Frequency count of each predicted POS tag",
        )


    # ----------------------------------------------
    # UNKNOWN WORDS
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">Unknown Word Analysis</div>',
        unsafe_allow_html=True
    )

    unknown_df = results[results["Unknown"] == True]

    if unknown_df.empty:

        st.success("All input words are present in the model vocabulary.")

    else:

        st.warning(
            f"{len(unknown_df)} word occurrence(s) were not found "
            "in the trained vocabulary."
        )

        st.dataframe(
            unknown_df[["Word", "Predicted tag"]],
            width="stretch",
            hide_index=True,
            alt="Unknown words not in the trained vocabulary and their predicted POS tags",
        )


    # ----------------------------------------------
    # DOWNLOAD RESULTS
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">Export Results</div>',
        unsafe_allow_html=True
    )

    csv_data = results.to_csv(
        index=False,
        encoding="utf-8-sig"
    ).encode("utf-8-sig")

    st.download_button(
        label="Download POS Predictions (CSV)",
        data=csv_data,
        file_name="Amharic_POS_Predictions.csv",
        mime="text/csv",
        width="stretch",
    )


# --------------------------------------------------
# EMPTY STATE
# --------------------------------------------------

else:

    st.markdown("---")

    st.markdown(
        """
        <div class="info-panel">
            <b>How to use the application</b><br><br>
            1. Enter an Amharic sentence or paragraph.<br>
            2. Select Analyze Text.<br>
            3. Review the predicted POS tags and statistics.<br>
            4. Download your results as a CSV file.
        </div>
        """,
        unsafe_allow_html=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown(
    """
    <div class="footer">
        Amharic POS Tagger | First-Order Hidden Markov Model<br>
       
    </div>
    """,
    unsafe_allow_html=True
)
