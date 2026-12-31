import streamlit as st
import pandas as pd
from model_bridge import generate_report

st.set_page_config(layout="wide", page_title="SOC Auto-Completion UI")
st.title("🛡️ Context-Aware Incident Report Auto-Completion")

@st.cache_data
def load_datasets():
    df_splits = pd.read_csv("data/splits/test.csv")
    
    df_model = pd.read_csv("data/model_ready/test.csv")
    
    df_splits['dropdown_label'] = df_splits['incident_id'].astype(str) + " - " + df_splits['incident_type'].astype(str)
    
    return df_splits, df_model

df_splits, df_model = load_datasets()

options = df_splits['dropdown_label'].tolist()
selected_label = st.selectbox("Select an Incident to Analyze:", options)

    
    
    
        
    




if st.button("Generate Incident Report"):
    
    selected_index = df_splits[df_splits['dropdown_label'] == selected_label].index[0]
    
    raw_data = df_splits.iloc[selected_index]
    model_input_text = df_model.iloc[selected_index]['input_text']
    
    ground_truth_report = df_model.iloc[selected_index]['target_text']
    
    with st.spinner('Running FLAN-T5 inference...'):
        try:
            live_model_output = generate_report(model_input_text)
            output_mode = "Live model inference"
            st.success(output_mode)
            
        except Exception as e:
            st.warning(f"Live model unavailable. Displaying Ground Truth data. (Error: {e})")
            live_model_output = ground_truth_report
            output_mode = "Reference text (not model inference)"
            
    col1, col2, col3 = st.columns(3)

    with col1:
        st.header("1. Raw Inputs")
        st.text_area("System Logs", raw_data.get('logs', 'N/A'), height=200, disabled=True)
        st.text_area("Chat Transcripts", raw_data.get('chat_transcript', 'N/A'), height=150, disabled=True)
        st.text_area("Executed Commands", raw_data.get('commands_executed', 'N/A'), height=80, disabled=True)

    with col2:
        st.header("2. Pipeline Output")
        st.caption("Clean, structured JSON representation (Stage 1).")
        import json
        try:
            parsed_json = json.loads(raw_data.get('stage1_json', '{}'))
            st.json(parsed_json)
        except:
            st.code(raw_data.get('stage1_json', 'N/A'))

    with col3:
        st.header("3. Auto-Completed Report")
        st.caption("NLP-driven insights directly from FLAN-T5 (or Ground Truth fallback).")
        st.text_area(output_mode, live_model_output, height=350)

    st.divider()
    st.subheader("📥 Export Final Report")
    
    report_text = f"""
    =========================================
    INCIDENT REPORT: {selected_label.upper()}
    =========================================

    OUTPUT MODE: {output_mode}
    {live_model_output}
    """

    st.download_button(
        label="Download Report as TXT",
        data=report_text,
        file_name=f"{selected_label}_report.txt",
        mime="text/plain"
    )

else:
    st.info("Select an incident and click the button to generate a report.")






