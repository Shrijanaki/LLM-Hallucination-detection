import json
import numpy as np
import fitz  # PyMuPDF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from openai import OpenAI


def extract_text_from_pdf(pdf_file):
    """Extract full text from an uploaded PDF file."""
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    full_text = ""
    for page in doc:
        full_text += page.get_text()
    return full_text.strip()


def chunk_text(text, chunk_size=300):
    """Split text into overlapping chunks for better matching."""
    words = text.split()
    chunks = []
    step = chunk_size // 2  # 50% overlap between chunks
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks


def get_similarity_score(response, chunks):
    """Compare LLM response against all PDF chunks using TF-IDF."""
    vectorizer = TfidfVectorizer()
    all_texts = [response] + chunks
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    response_vec = tfidf_matrix[0]
    chunk_vecs = tfidf_matrix[1:]
    scores = cosine_similarity(response_vec, chunk_vecs)[0]
    best_idx = int(np.argmax(scores))
    return float(scores[best_idx]), chunks[best_idx]


def classify_hallucination(score):
    """Classify hallucination severity based on similarity score."""
    if score >= 0.3:
        return "✅ No Hallucination", "green"
    elif score >= 0.1:
        return "⚠️ Mild Hallucination", "orange"
    else:
        return "🚨 Severe Hallucination", "red"


def evaluate_response(question, llm_response, pdf_chunks):
    """Full evaluation pipeline for a single response against PDF chunks."""
    score, best_chunk = get_similarity_score(llm_response, pdf_chunks)
    severity, color = classify_hallucination(score)

    return {
        "question": question,
        "llm_response": llm_response,
        "best_matching_chunk": best_chunk[:300] + "..." if len(best_chunk) > 300 else best_chunk,
        "similarity_score": round(score, 4),
        "hallucination_severity": severity,
        "color": color
    }


def batch_evaluate(responses_list, pdf_chunks):
    """Evaluate a batch of question-response pairs."""
    results = []
    for item in responses_list:
        result = evaluate_response(item['question'], item['response'], pdf_chunks)
        results.append(result)
    return results


def get_llm_response(question, api_key, context=None):
    """Call OpenAI GPT-3.5-turbo and get a response for the question."""
    client = OpenAI(api_key=api_key)

    system_prompt = "You are a helpful assistant. Answer the question factually and concisely in 1-2 sentences."
    if context:
        system_prompt += f"\n\nUse the following context to answer:\n{context[:2000]}"

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ],
        max_tokens=150,
        temperature=0.0
    )
    return response.choices[0].message.content.strip()
