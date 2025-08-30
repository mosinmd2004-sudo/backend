import streamlit as st
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Initialize the Sentence Transformer model
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

embedding_model = load_embedding_model()

# Function to chunk text (simple chunking for now)
def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    if not text:
        return chunks
    
    words = text.split()
    if len(words) <= chunk_size:
        return [" ".join(words)]

    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
    return chunks

# Backend QA function
def answer_question_from_pdf_backend(pdf_texts, question):
    all_chunks = []
    for text in pdf_texts:
        all_chunks.extend(chunk_text(text))

    if not all_chunks:
        return "No text available from PDFs to answer the question."

    # Generate embeddings for all chunks
    chunk_embeddings = embedding_model.encode(all_chunks, show_progress_bar=False)

    # Generate embedding for the question
    question_embedding = embedding_model.encode([question], show_progress_bar=False)[0]

    # Calculate cosine similarity between question and chunk embeddings
    similarities = cosine_similarity([question_embedding], chunk_embeddings)[0]

    # Get the index of the most similar chunk
    most_similar_chunk_idx = np.argmax(similarities)
    most_relevant_chunk = all_chunks[most_similar_chunk_idx]

    # --- LLM Integration (Placeholder) ---
    # In a real application, you would send most_relevant_chunk and question to an LLM
    # For example, using OpenAI:
    # import openai
    # openai.api_key = st.secrets["OPENAI_API_KEY"] # Store your API key securely
    # response = openai.chat.completions.create(
    #     model="gpt-3.5-turbo",
    #     messages=[
    #         {"role": "system", "content": "You are a helpful assistant that answers questions based on provided text."},
    #         {"role": "user", "content": f"Context: {most_relevant_chunk}\n\nQuestion: {question}\n\nAnswer:"}
    #     ]
    # )
    # return response.choices[0].message.content
    
    # For demonstration, we'll just return the most relevant chunk and the question
    # as a "simulated" answer.
    st.info(f"Most relevant chunk (similarity: {similarities[most_similar_chunk_idx]:.2f}):\n\n```\n{most_relevant_chunk[:500]}...\n```") # Show relevant chunk for debugging

    # This is where your LLM would synthesize an answer based on the chunk and question
    # Dummy LLM response for now:
    return f"Based on the most relevant information from your documents:\n\n'{most_relevant_chunk}'\n\n(A real AI would now synthesize an answer to '{question}' using this context.)"

# Function to extract text from uploaded PDFs
def extract_text_from_pdfs(pdf_files):
    texts = []
    for pdf_file in pdf_files:
        reader = PdfReader(pdf_file)
        text = ""
        for page in reader.pages:
            extracted_text = page.extract_text()
            if extracted_text:
                text += extracted_text + "\n" # Add newline for better separation
        texts.append(text)
    return texts

# Streamlit UI
st.set_page_config(page_title="StudyMate - AI Academic Assistant", layout="centered")

st.title("📘 StudyMate")
st.markdown("Upload your study materials and ask questions in natural language.")

# Upload PDFs
uploaded_pdfs = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)

# Session state to store processed texts
if 'pdf_texts' not in st.session_state:
    st.session_state['pdf_texts'] = []

if uploaded_pdfs:
    # Check if new PDFs are uploaded or existing ones are re-uploaded
    # This prevents reprocessing if the same files are selected again
    current_uploaded_file_names = {f.name for f in uploaded_pdfs}
    previous_uploaded_file_names = {f.name for f in st.session_state.get('last_uploaded_files', [])}

    if current_uploaded_file_names != previous_uploaded_file_names:
        with st.spinner("📄 Extracting text from PDFs..."):
            st.session_state['pdf_texts'] = extract_text_from_pdfs(uploaded_pdfs)
            st.session_state['last_uploaded_files'] = uploaded_pdfs
        st.success("✅ PDFs uploaded and processed.")
    else:
        st.info("PDFs already processed. Ask a question or upload new ones.")

    # Input for natural language question
    question = st.text_input("💬 Ask a question based on the uploaded documents:")

    if question and st.session_state['pdf_texts']:
        with st.spinner("🤖 Thinking..."):
            answer = answer_question_from_pdf_backend(st.session_state['pdf_texts'], question)
        st.markdown("### 🧠 Answer:")
        st.write(answer)
    elif question and not st.session_state['pdf_texts']:
        st.warning("Please upload PDFs first before asking a question.")

else:
    st.info("Please upload at least one PDF to begin.")
    st.session_state['pdf_texts'] = [] # Clear texts if no PDFs are uploaded

# Optional footer
st.markdown("---")
st.markdown("Made with ❤️ by StudyMate Team")