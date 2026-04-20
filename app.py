import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from evaluator import extract_text_from_pdf, chunk_text, evaluate_response, batch_evaluate, get_llm_response

# Page config
st.set_page_config(
    page_title="LLM Hallucination Evaluator",
    page_icon="🔍",
    layout="wide"
)

# Header
st.title("🔍 LLM Response Evaluation Framework")
st.markdown("**Upload any PDF — then detect and score hallucinations in LLM responses against its content.**")
st.divider()

# Sidebar
st.sidebar.title("⚙️ Settings")
mode = st.sidebar.radio("Evaluation Mode", ["Single Response", "Batch Evaluation"])
st.sidebar.divider()
api_key = st.sidebar.text_input("🔑 OpenAI API Key", type="password", placeholder="sk-...")
st.sidebar.caption("Your key is never stored or logged.")
st.sidebar.divider()
st.sidebar.markdown("**Scoring Guide**")
st.sidebar.success("✅ Score ≥ 0.30 → No Hallucination")
st.sidebar.warning("⚠️ Score 0.10–0.29 → Mild Hallucination")
st.sidebar.error("🚨 Score < 0.10 → Severe Hallucination")

# ── PDF UPLOAD ────────────────────────────────────────────────
st.subheader("📄 Step 1 — Upload your PDF")
uploaded_pdf = st.file_uploader("Upload a PDF to use as ground truth", type=["pdf"])

pdf_chunks = None
if uploaded_pdf:
    with st.spinner("Extracting text from PDF..."):
        pdf_text = extract_text_from_pdf(uploaded_pdf)
        pdf_chunks = chunk_text(pdf_text)

    st.success(f"✅ PDF loaded! Extracted {len(pdf_text.split())} words across {len(pdf_chunks)} chunks.")

    with st.expander("📖 Preview extracted PDF text"):
        st.text(pdf_text[:2000] + "..." if len(pdf_text) > 2000 else pdf_text)

    st.divider()

    # ── SINGLE MODE ──────────────────────────────────────────────
    if mode == "Single Response":
        st.subheader("🧪 Step 2 — Evaluate a Single Response")

        col1, col2 = st.columns(2)
        with col1:
            question = st.text_input("Enter your question:", placeholder="Ask something about the PDF...")

            if st.button("⚡ Auto-fetch from ChatGPT", use_container_width=True):
                if not api_key:
                    st.warning("Please enter your OpenAI API key in the sidebar.")
                elif not question:
                    st.warning("Please enter a question first.")
                else:
                    with st.spinner("Fetching response from ChatGPT..."):
                        try:
                            # Pass PDF context to ChatGPT for better answers
                            context = pdf_text[:3000]
                            fetched = get_llm_response(question, api_key, context=context)
                            st.session_state['llm_response'] = fetched
                            st.success(f"ChatGPT says: *{fetched}*")
                        except Exception as e:
                            st.error(f"API error: {e}")

        with col2:
            llm_response = st.text_area(
                "LLM Response (auto-filled or paste manually):",
                value=st.session_state.get('llm_response', ''),
                placeholder="Paste the LLM response here or use Auto-fetch...",
                height=120
            )

        if st.button("🔍 Evaluate", use_container_width=True):
            if question and llm_response:
                with st.spinner("Evaluating response against PDF..."):
                    result = evaluate_response(question, llm_response, pdf_chunks)

                st.divider()
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Similarity Score", f"{result['similarity_score']:.4f}")
                with col2:
                    st.metric("Hallucination Severity", result['hallucination_severity'])
                with col3:
                    score = result['similarity_score']
                    confidence = "High" if score >= 0.3 else "Medium" if score >= 0.1 else "Low"
                    st.metric("Response Reliability", confidence)

                st.divider()
                st.markdown("**📌 Most Relevant PDF Section:**")
                st.info(result['best_matching_chunk'])

                # Score gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=result['similarity_score'],
                    domain={'x': [0, 1], 'y': [0, 1]},
                    title={'text': "Hallucination Score"},
                    gauge={
                        'axis': {'range': [0, 1]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [0, 0.1], 'color': "#ff4b4b"},
                            {'range': [0.1, 0.3], 'color': "#ffa500"},
                            {'range': [0.3, 1], 'color': "#00cc44"}
                        ],
                        'threshold': {
                            'line': {'color': "black", 'width': 4},
                            'thickness': 0.75,
                            'value': result['similarity_score']
                        }
                    }
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("Please enter both a question and a response.")

    # ── BATCH MODE ────────────────────────────────────────────────
    else:
        st.subheader("📦 Step 2 — Batch Evaluation")
        st.markdown("Enter multiple questions below. Auto-fetch will get ChatGPT answers for all of them at once.")

        default_data = pd.DataFrame({
            "question": ["", "", "", "", ""],
            "response": ["", "", "", "", ""]
        })

        if st.button("⚡ Auto-fill all responses from ChatGPT", use_container_width=True):
            if not api_key:
                st.warning("Please enter your OpenAI API key in the sidebar.")
            else:
                questions = [q for q in default_data['question'] if q.strip()]
                if not questions:
                    st.warning("Please enter at least one question.")
                else:
                    with st.spinner("Fetching all responses from ChatGPT..."):
                        try:
                            auto_responses = []
                            for q in questions:
                                resp = get_llm_response(q, api_key, context=pdf_text[:3000])
                                auto_responses.append(resp)
                            st.session_state['batch_responses'] = auto_responses
                            st.success("All responses fetched!")
                        except Exception as e:
                            st.error(f"API error: {e}")

        edited_df = st.data_editor(default_data, num_rows="dynamic", use_container_width=True)

        if st.button("🚀 Run Batch Evaluation", use_container_width=True):
            filled_df = edited_df[edited_df['question'].str.strip() != ""]
            if len(filled_df) > 0:
                with st.spinner("Evaluating all responses against PDF..."):
                    responses_list = filled_df.to_dict('records')
                    results = batch_evaluate(responses_list, pdf_chunks)
                    results_df = pd.DataFrame(results)

                st.divider()
                st.subheader("📊 Evaluation Results")

                total = len(results_df)
                no_hall = len(results_df[results_df['hallucination_severity'].str.contains('No')])
                mild = len(results_df[results_df['hallucination_severity'].str.contains('Mild')])
                severe = len(results_df[results_df['hallucination_severity'].str.contains('Severe')])

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Total Evaluated", total)
                col2.metric("✅ No Hallucination", no_hall)
                col3.metric("⚠️ Mild Hallucination", mild)
                col4.metric("🚨 Severe Hallucination", severe)

                st.divider()

                display_df = results_df[['question', 'llm_response', 'similarity_score', 'hallucination_severity', 'best_matching_chunk']]
                display_df.columns = ['Question', 'LLM Response', 'Score', 'Severity', 'Most Relevant PDF Section']
                st.dataframe(display_df, use_container_width=True)

                st.divider()

                col1, col2 = st.columns(2)
                with col1:
                    severity_counts = results_df['hallucination_severity'].value_counts().reset_index()
                    severity_counts.columns = ['Severity', 'Count']
                    fig_pie = px.pie(
                        severity_counts,
                        names='Severity',
                        values='Count',
                        title='Hallucination Distribution',
                        color_discrete_map={
                            '✅ No Hallucination': '#00cc44',
                            '⚠️ Mild Hallucination': '#ffa500',
                            '🚨 Severe Hallucination': '#ff4b4b'
                        }
                    )
                    st.plotly_chart(fig_pie, use_container_width=True)

                with col2:
                    fig_bar = px.bar(
                        results_df,
                        x='question',
                        y='similarity_score',
                        title='Similarity Scores per Response',
                        color='similarity_score',
                        color_continuous_scale=['red', 'orange', 'green'],
                        range_color=[0, 1]
                    )
                    fig_bar.update_layout(xaxis_tickangle=-45)
                    st.plotly_chart(fig_bar, use_container_width=True)

                csv = display_df.to_csv(index=False)
                st.download_button("⬇️ Download Results as CSV", csv, "evaluation_results.csv", "text/csv", use_container_width=True)
            else:
                st.warning("Please add at least one question-response pair.")

else:
    st.info("👆 Please upload a PDF to get started.")

st.divider()
st.caption("Built by Shrijanaki Kumar | LLM Evaluation Framework | Python · Streamlit · PyMuPDF · Scikit-learn · OpenAI")
