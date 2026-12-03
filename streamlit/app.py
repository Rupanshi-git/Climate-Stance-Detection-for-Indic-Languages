
import streamlit as st
import pandas as pd
import requests
import time
import io
from defusedxml import ElementTree as SafeET
import xml.etree.ElementTree as ET

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Indic Climate Stance Detection",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. BACKEND CONFIGURATION
# ==========================================

try:
    API_BASE_URL = st.secrets.get(
        "API_BASE_URL", ""
    ).rstrip("/")
except Exception:
    API_BASE_URL = ""

LABELS = ["Favour", "Against", "None"]

# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #f0f7f2;
    color: #173b28;
}

h1, h2, h3 {
    color: #166534 !important;
}

.stButton > button,
.stDownloadButton > button {
    background-color: #166534;
    color: white;
    border-radius: 8px;
    width: 100%;
    border: none;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #14532d;
    color: white;
}

[data-testid="stMetric"] {
    background-color: #ffffff;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #d1e7d8;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #166534;
}

[data-testid="stSidebar"] {
    background-color: #e1efe5;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================

def check_backend():

    if not API_BASE_URL:
        return False

    try:
        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=10
        )

        response.raise_for_status()

        return response.json().get(
            "model_loaded", False
        )

    except Exception:
        return False


def predict_single(text):

    if not API_BASE_URL:
        raise ValueError("Backend URL is not configured.")

    response = requests.post(
        f"{API_BASE_URL}/predict",
        json={"text": text},
        timeout=120
    )

    response.raise_for_status()

    return response.json()


def predict_batch(texts):

    if not API_BASE_URL:
        raise ValueError("Backend URL is not configured.")

    response = requests.post(
        f"{API_BASE_URL}/predict_batch",
        json={"texts": texts},
        timeout=300
    )

    response.raise_for_status()

    predictions = response.json()["predictions"]

    if len(predictions) != len(texts):
        raise ValueError("Prediction count mismatch.")

    if any(label not in LABELS for label in predictions):
        raise ValueError("Unexpected prediction label.")

    return predictions


def local_tag(tag):

    return tag.split("}")[-1].lower()


# ==========================================
# 5. CSV AND XML FILE PROCESSING
# ==========================================

def read_input_file(uploaded_file):

    filename = uploaded_file.name.lower()
    file_data = uploaded_file.getvalue()

    if len(file_data) > 10 * 1024 * 1024:
        raise ValueError("Maximum file size is 10 MB.")

    # CSV FILE
    if filename.endswith(".csv"):

        df = pd.read_csv(
            io.BytesIO(file_data),
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig"
        )

        df.columns = [
            str(col).strip().lower()
            for col in df.columns
        ]

    # XML FILE
    elif filename.endswith(".xml"):

        root = SafeET.fromstring(file_data)

        records = []

        for element in root.iter():

            children = {
                local_tag(child.tag): child
                for child in element
            }

            text_element = None

            for field in [
                "text",
                "comment",
                "sentence",
                "content",
                "tweet",
                "post"
            ]:

                if field in children:
                    text_element = children[field]
                    break

            if text_element is None:
                continue

            record_id = element.get("id")

            if record_id is None:

                for field in [
                    "id",
                    "comment_id",
                    "tweet_id",
                    "post_id"
                ]:

                    if field in children:

                        record_id = "".join(
                            children[field].itertext()
                        ).strip()

                        break

            if record_id is None:
                continue

            comment_text = "".join(
                text_element.itertext()
            ).strip()

            records.append({
                "id": str(record_id),
                "text": comment_text
            })

        df = pd.DataFrame(
            records,
            columns=["id", "text"]
        )

    else:
        raise ValueError(
            "Only CSV and XML files are supported."
        )

    if not {"id", "text"}.issubset(df.columns):

        raise ValueError(
            "The file must contain id and text fields."
        )

    df = df[["id", "text"]].copy()

    df["id"] = df["id"].astype(str).str.strip()
    df["text"] = df["text"].astype(str).str.strip()

    if df.empty:
        raise ValueError(
            "No valid comments were found in the file."
        )

    if df["id"].eq("").any():
        raise ValueError("Comment IDs cannot be empty.")

    if df["text"].eq("").any():
        raise ValueError("Comments cannot be empty.")

    if df["text"].str.len().gt(2000).any():
        raise ValueError(
            "Each comment must contain at most 2000 characters."
        )

    return df


# ==========================================
# 6. XML OUTPUT GENERATION
# ==========================================

def dataframe_to_xml(df):

    root = ET.Element("predictions")

    for _, row in df.iterrows():

        prediction = ET.SubElement(
            root, "prediction"
        )

        ET.SubElement(
            prediction, "id"
        ).text = str(row["id"])

        ET.SubElement(
            prediction, "predicted_stance"
        ).text = str(row["predicted_stance"])

    ET.indent(root, space="    ")

    return ET.tostring(
        root,
        encoding="utf-8",
        xml_declaration=True
    )


# ==========================================
# 7. APPLICATION HEADER
# ==========================================

st.title("🌍 Indic Climate Stance Detection")

st.markdown(
    "Multilingual climate stance classification using "
    "**Gemma 3 12B fine-tuned with QLoRA**."
)

st.info(
    "Climate Claim: Climate change and global warming "
    "is a serious concern."
)

# ==========================================
# 8. SIDEBAR
# ==========================================

with st.sidebar:

    st.header("🌱 Model Information")

    st.write("**Model:** Gemma 3 12B")
    st.write("**Fine-tuning:** QLoRA")
    st.write("**Quantization:** 4-bit")
    st.write("**LoRA Rank:** 16")
    st.write("**LoRA Alpha:** 32")
    st.write("**Languages:** Hindi and Bengali")
    st.write("**Backend:** FastAPI")
    st.write("**Frontend:** Streamlit")

    st.divider()

    st.subheader("Backend Status")

    backend_ready = check_backend()

    if backend_ready:
        st.success("🟢 Backend Connected")

    elif not API_BASE_URL:
        st.warning("Backend URL not configured")

    else:
        st.error("🔴 Backend Offline")

    st.button("Refresh Connection")

    st.divider()

    st.subheader("Stance Categories")

    st.success("Favour")
    st.error("Against")
    st.info("None")

    st.divider()

    st.markdown(
        "[Hugging Face Model]"
        "(https://huggingface.co/"
        "rupanshi-dhanger/climate-stance-detection)"
    )

    st.markdown(
        "[GitHub Repository]"
        "(https://github.com/Rupanshi-git/"
        "Climate-Stance-Detection-for-Indic-Languages)"
    )

# ==========================================
# 9. APPLICATION TABS
# ==========================================

single_tab, batch_tab, about_tab = st.tabs([
    "🔍 Single Prediction",
    "📁 Bulk File Prediction",
    "ℹ️ About Project"
])

# ==========================================
# 10. SINGLE COMMENT PREDICTION
# ==========================================

with single_tab:

    st.header("Single Comment Prediction")

    st.write(
        "Enter a Hindi or Bengali comment to determine "
        "its stance towards climate change."
    )

    examples = {
        "Select an example": "",
        "Hindi - Favour":
            "जलवायु परिवर्तन एक गंभीर समस्या है।",
        "Hindi - Against":
            "जलवायु परिवर्तन सिर्फ एक अफवाह है।",
        "Hindi - None":
            "आज मौसम अच्छा है।",
        "Bengali - Favour":
            "জলবায়ু পরিবর্তন একটি গুরুতর সমস্যা।",
        "Bengali - Against":
            "জলবায়ু পরিবর্তন কোনো সমস্যা নয়।",
        "Bengali - None":
            "আজ আবহাওয়া ভালো।"
    }

    def load_example():

        st.session_state["comment_input"] = examples[
            st.session_state["selected_example"]
        ]

    st.selectbox(
        "Try an example",
        list(examples.keys()),
        key="selected_example",
        on_change=load_example
    )

    text = st.text_area(
        "Enter your comment",
        height=150,
        max_chars=2000,
        placeholder="Type a Hindi or Bengali comment...",
        key="comment_input"
    )

    if st.button(
        "Predict Stance",
        key="single_predict"
    ):

        st.session_state.pop("single_result", None)

        if not text.strip():

            st.warning("Please enter a comment.")

        elif not backend_ready:

            st.error(
                "Backend is offline. "
                "Please check the backend connection."
            )

        else:

            try:

                with st.spinner(
                    "Analyzing your comment..."
                ):

                    start_time = time.time()

                    result = predict_single(
                        text.strip()
                    )

                    elapsed = time.time() - start_time

                    stance = result["predicted_stance"]

                    confidence = float(
                        result["confidence"]
                    )

                    st.session_state["single_result"] = {
                        "text": text.strip(),
                        "stance": stance,
                        "confidence": confidence,
                        "elapsed": elapsed
                    }

            except Exception as e:

                st.error(f"Prediction failed: {e}")

    saved = st.session_state.get("single_result")

    if saved and saved["text"] == text.strip():

        stance = saved["stance"]
        confidence = saved["confidence"]

        st.divider()
        st.subheader("Prediction Result")

        if stance == "Favour":

            st.success(
                "🌱 Predicted Stance: Favour"
            )

        elif stance == "Against":

            st.error(
                "❌ Predicted Stance: Against"
            )

        else:

            st.info(
                "⚪ Predicted Stance: None"
            )

        col1, col2 = st.columns(2)

        col1.metric(
            "Confidence Score",
            f"{confidence:.2f}%"
        )

        col2.metric(
            "Response Time",
            f"{saved['elapsed']:.2f} seconds"
        )

        st.progress(
            max(
                0.0,
                min(confidence / 100, 1.0)
            )
        )

        if stance == "Favour":

            st.write(
                "The comment supports the claim that "
                "climate change is a serious concern."
            )

        elif stance == "Against":

            st.write(
                "The comment opposes the climate claim."
            )

        else:

            st.write(
                "The comment does not express a clear "
                "stance towards the climate claim."
            )

# ==========================================
# 11. BULK CSV AND XML PREDICTION
# ==========================================

with batch_tab:

    st.header("Bulk File Prediction")

    st.write(
        "Upload a CSV or XML file containing multiple "
        "Hindi and Bengali comments."
    )

    st.info(
        "Supported formats: CSV (.csv) and XML (.xml)"
    )

    # Sample CSV

    sample_df = pd.DataFrame({

        "id": [
            "001",
            "002",
            "003",
            "004",
            "005",
            "006"
        ],

        "text": [

            "जलवायु परिवर्तन एक गंभीर समस्या है।",

            "जलवायु परिवर्तन सिर्फ एक अफवाह है।",

            "आज मौसम अच्छा है।",

            "জলবায়ু পরিবর্তন একটি গুরুতর সমস্যা।",

            "জলবায়ু পরিবর্তন কোনো সমস্যা নয়।",

            "আজ আবহাওয়া ভালো।"

        ]

    })

    # Sample XML

    sample_root = ET.Element("comments")

    for _, row in sample_df.iterrows():

        comment = ET.SubElement(
            sample_root, "comment"
        )

        ET.SubElement(
            comment, "id"
        ).text = row["id"]

        ET.SubElement(
            comment, "text"
        ).text = row["text"]

    ET.indent(sample_root, space="    ")

    sample_xml = ET.tostring(
        sample_root,
        encoding="utf-8",
        xml_declaration=True
    )

    st.subheader("Download Sample Input Files")

    sample_col1, sample_col2 = st.columns(2)

    with sample_col1:

        st.download_button(
            "⬇ Download Sample CSV",
            sample_df.to_csv(
                index=False
            ).encode("utf-8-sig"),
            file_name="sample_input.csv",
            mime="text/csv"
        )

    with sample_col2:

        st.download_button(
            "⬇ Download Sample XML",
            sample_xml,
            file_name="sample_input.xml",
            mime="application/xml"
        )

    # File format instructions

    with st.expander("View supported file formats"):

        st.markdown("**CSV Format**")

        st.code("""
id,text
001,जलवायु परिवर्तन एक गंभीर समस्या है।
002,জলবায়ু পরিবর্তন কোনো সমস্যা নয়।
        """, language="text")

        st.markdown("**XML Format**")

        st.code("""
<comments>
    <comment>
        <id>001</id>
        <text>जलवायु परिवर्तन एक गंभीर समस्या है।</text>
    </comment>
    <comment>
        <id>002</id>
        <text>জলবায়ু পরিবর্তন কোনো সমস্যা নয়।</text>
    </comment>
</comments>
        """, language="xml")

    # File uploader

    uploaded_file = st.file_uploader(
        "Upload your CSV or XML file",
        type=["csv", "xml"]
    )

    if uploaded_file is not None:

        try:

            df = read_input_file(uploaded_file)

            st.success(
                f"Successfully loaded {len(df)} comments."
            )

            file_col1, file_col2 = st.columns(2)

            file_col1.metric(
                "Total Comments",
                len(df)
            )

            file_col2.metric(
                "File Format",
                uploaded_file.name.split(".")[-1].upper()
            )

            st.subheader("Input File Preview")

            st.dataframe(
                df.head(10),
                use_container_width=True,
                hide_index=True
            )

            # Start batch prediction

            if st.button(
                "Start Bulk Prediction",
                key="bulk_predict"
            ):

                st.session_state.pop(
                    "batch_results", None
                )

                if not backend_ready:

                    st.error(
                        "Backend is offline. "
                        "Please restore the connection."
                    )

                else:

                    texts = df["text"].tolist()

                    predictions = []

                    batch_size = 8

                    progress_bar = st.progress(0)

                    status_text = st.empty()

                    start_time = time.time()

                    try:

                        for i in range(
                            0,
                            len(texts),
                            batch_size
                        ):

                            batch = texts[
                                i:i + batch_size
                            ]

                            batch_predictions = (
                                predict_batch(batch)
                            )

                            predictions.extend(
                                batch_predictions
                            )

                            completed = len(predictions)

                            progress_bar.progress(
                                completed / len(texts)
                            )

                            status_text.write(
                                f"Processing: {completed} "
                                f"of {len(texts)} comments"
                            )

                        output_df = pd.DataFrame({

                            "id": df["id"],

                            "predicted_stance":
                                predictions

                        })

                        st.session_state[
                            "batch_results"
                        ] = output_df

                        st.session_state[
                            "batch_source"
                        ] = uploaded_file.getvalue()

                        st.session_state[
                            "batch_elapsed"
                        ] = time.time() - start_time

                        st.success(
                            "All comments processed successfully!"
                        )

                    except Exception as e:

                        st.error(
                            f"Bulk prediction failed: {e}"
                        )

            # Display saved prediction results

            if (

                "batch_results" in st.session_state

                and st.session_state.get(
                    "batch_source"
                ) == uploaded_file.getvalue()

            ):

                output_df = st.session_state[
                    "batch_results"
                ]

                counts = output_df[
                    "predicted_stance"
                ].value_counts().reindex(
                    LABELS,
                    fill_value=0
                )

                st.divider()

                st.subheader("Prediction Summary")

                c1, c2, c3, c4 = st.columns(4)

                c1.metric(
                    "Total",
                    len(output_df)
                )

                c2.metric(
                    "Favour",
                    int(counts["Favour"])
                )

                c3.metric(
                    "Against",
                    int(counts["Against"])
                )

                c4.metric(
                    "None",
                    int(counts["None"])
                )

                st.write(
                    "Total processing time: "
                    f"{st.session_state['batch_elapsed']:.2f}"
                    " seconds"
                )

                # Distribution chart

                st.subheader("Stance Distribution")

                chart_df = pd.DataFrame({
                    "Stance": LABELS,
                    "Count": [
                        int(counts[label])
                        for label in LABELS
                    ],
                    "Color": [
                        "#16a34a",
                        "#dc2626",
                        "#64748b"
                    ]
                })

                st.bar_chart(
                    chart_df,
                    x="Stance",
                    y="Count",
                    color="Color"
                )

                # Percentage distribution

                st.subheader("Percentage Distribution")

                for label in LABELS:

                    percentage = (
                        counts[label] / len(output_df)
                    ) * 100

                    st.write(
                        f"**{label}: {percentage:.2f}%**"
                    )

                    st.progress(
                        float(percentage / 100)
                    )

                # Prediction preview

                st.subheader("Prediction Preview")

                st.dataframe(
                    output_df,
                    use_container_width=True,
                    hide_index=True
                )

                # Download results

                st.subheader("Download Prediction Results")

                download_col1, download_col2 = st.columns(2)

                with download_col1:

                    st.download_button(
                        "⬇ Download Predictions CSV",

                        output_df.to_csv(
                            index=False
                        ).encode("utf-8-sig"),

                        file_name="stance_predictions.csv",

                        mime="text/csv"
                    )

                with download_col2:

                    st.download_button(
                        "⬇ Download Predictions XML",

                        dataframe_to_xml(output_df),

                        file_name="stance_predictions.xml",

                        mime="application/xml"
                    )

                st.caption(
                    "Output files contain only "
                    "id and predicted_stance."
                )

        except Exception as e:

            st.error(
                f"Unable to process uploaded file: {e}"
            )

# ==========================================
# 12. ABOUT PROJECT
# ==========================================

with about_tab:

    st.header("About the Project")

    st.markdown("""
    **Indic Climate Stance Detection** is a multilingual
    Natural Language Processing application designed to
    identify the stance expressed in Hindi and Bengali
    comments regarding climate change and global warming.

    The system uses a Gemma 3 12B large language model
    fine-tuned using Quantized Low-Rank Adaptation
    (QLoRA).
    """)

    st.subheader("Project Objective")

    st.write(
        "To automatically classify multilingual comments "
        "into Favour, Against and None categories based "
        "on their stance towards the climate claim."
    )

    st.subheader("Model Information")

    model_info = pd.DataFrame({

        "Parameter": [

            "Base Model",
            "Fine-tuning Method",
            "Quantization",
            "LoRA Rank",
            "LoRA Alpha",
            "Supported Languages",
            "Classification Labels",
            "Backend Framework",
            "Frontend Framework"

        ],

        "Configuration": [

            "Gemma 3 12B",
            "QLoRA",
            "4-bit",
            "16",
            "32",
            "Hindi and Bengali",
            "Favour, Against, None",
            "FastAPI",
            "Streamlit"

        ]

    })

    st.dataframe(
        model_info,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Stance Categories")

    st.success(
        "Favour: Supports the climate change claim."
    )

    st.error(
        "Against: Opposes the climate change claim."
    )

    st.info(
        "None: Does not express a clear stance."
    )

    st.subheader("System Architecture")

    st.code("""
Single Comment / CSV / XML
             |
             v
     Streamlit Frontend
             |
             v
      FastAPI Backend
             |
             v
    Text Preprocessing
             |
             v
   Gemma 3 12B + QLoRA
             |
             v
 Favour / Against / None
             |
             v
 Prediction Results
             |
             v
 CSV / XML Download
    """, language="text")

    st.subheader("Technologies Used")

    st.markdown("""
    - Python
    - Streamlit
    - FastAPI
    - PyTorch
    - Hugging Face Transformers
    - Unsloth
    - PEFT and QLoRA
    - Pandas
    - XML Processing
    - GitHub
    - Hugging Face Hub
    """)

# ==========================================
# 13. FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="text-align:center; color:#166534;">
    <b>Indic Climate Stance Detection</b><br>
    Natural Language Processing Project<br>
    Powered by Gemma 3 12B and QLoRA
</div>
""", unsafe_allow_html=True)
