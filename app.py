import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

# Load environment variables from the .env file
load_dotenv()

def get_transcript(video_id):
    """
    Attempts to fetch the transcript automatically.
    Returns None if it fails, allowing the UI to trigger manual input.
    """
    try:
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id)
        transcript = " ".join([d['text'] for d in transcript_list])
        return transcript
    except Exception as e:
        st.warning(f"Could not fetch transcript automatically: {e}")
        return None

# Streamlit UI Configuration
st.set_page_config(page_title="YouTube Chatbot", page_icon="📺")
st.title("📺 Chat with any YouTube Video")

# Input for the YouTube URL
video_url = st.text_input("Paste the YouTube Video URL here:")

if video_url:
    # Extract the Video ID from the URL
    try:
        if "v=" in video_url:
            video_id = video_url.split("v=")[1].split("&")[0]
        else:
            video_id = video_url.split("/")[-1].split("?")[0]
    except Exception:
        st.error("Invalid YouTube URL")
        st.stop()
    
    st.video(video_url)

    # Initialize session state for the transcript if it doesn't exist
    if "current_transcript" not in st.session_state:
        st.session_state.current_transcript = None

    # Step 1: Attempt to process the video automatically
    if st.button("Process Video"):
        with st.spinner("Attempting to fetch transcript..."):
            fetched_transcript = get_transcript(video_id)
            if fetched_transcript:
                st.session_state.current_transcript = fetched_transcript
                st.success("Transcript fetched successfully! Click 'Build Chatbot Index' below.")

    # Step 2: Fallback condition for manual transcript entry
    # This shows up if the user tried processing but it failed
    if st.session_state.current_transcript is None and video_url:
        manual_transcript = st.text_area("Automatic fetch failed or hasn't run. Paste the transcript text here manually:")
        if manual_transcript:
            st.session_state.current_transcript = manual_transcript

    # Step 3: Build the RAG pipeline once we have a transcript (either auto or manual)
    if st.session_state.current_transcript:
        if st.button("Build Chatbot Index"):
            with st.spinner("Building the RAG pipeline..."):
                # Text Splitting
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                chunks = text_splitter.split_text(st.session_state.current_transcript)
                
                # Embedding and Vector Store Setup using Gemini Embeddings
                embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2")
                vectorstore = FAISS.from_texts(chunks, embeddings)
                
                # Store the retriever in session state
                st.session_state.retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
                st.success("Video indexed successfully! You can now ask questions below.")

# Chat Interface
if "retriever" in st.session_state:
    st.divider()
    st.subheader("💬 Chat with the Video")
    
    # 1. Initialize chat history in session state
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # 2. Display previous chat messages so the conversation stays on screen
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # 3. Create a continuous chat input box pinned to the bottom
    question = st.chat_input("Ask a question about the video... (Type 'exit' to clear history)")
    
    if question:
        # 4. Check if the user typed "exit" to clear the screen
        if question.strip().lower() == "exit":
            st.session_state.chat_history = []
            st.rerun()
            
        # 5. Immediately display the user's new question
        with st.chat_message("user"):
            st.markdown(question)
        st.session_state.chat_history.append({"role": "user", "content": question})

        # 6. Generate and display the AI's response
        with st.chat_message("assistant"):
            with st.spinner("Generating answer..."):
                
                # Define the Prompt
                template = """You are a helpful assistant. Answer only from the provided transcript context. If the context is insufficient, just say you don't know.
                
                Context: {context}
                
                Question: {question}
                
                Answer:"""
                prompt = PromptTemplate.from_template(template)
                
                # Setup the LLM
                llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
                
                # Helper function to merge retrieved documents
                def format_docs(docs):
                    return "\n\n".join(doc.page_content for doc in docs)
                
                # Build the LCEL Chain
                rag_chain = (
                    RunnableParallel(
                        {"context": st.session_state.retriever | format_docs, "question": RunnablePassthrough()}
                    )
                    | prompt
                    | llm
                    | StrOutputParser()
                )
                
                # Execute the chain and stream the result to the UI
                response = rag_chain.invoke(question)
                st.markdown(response)
                
        # 7. Save the AI's response to the history so it remains on screen
        st.session_state.chat_history.append({"role": "assistant", "content": response})