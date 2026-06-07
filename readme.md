# 📺 YouTube RAG Chatbot 🤖

An interactive web application that allows you to have a continuous conversation with any YouTube video. Built with **Streamlit**, **LangChain**, and **Google Gemini**, this tool extracts video transcripts, indexes them using a local vector database, and uses Retrieval-Augmented Generation (RAG) to answer your questions accurately based solely on the video's content.


## 📸 Screenshots

![Entering a YouTube URL](screenshots/1.png)
*1. Entering a YouTube URL*

![Processing the video](screenshots/3.png)
*2. Processing the video*

![The Chat Interface](screenshots/5.png)
*3. The Chat Interface*

![Having a continuous conversation](screenshots/6.png)
*4. Having a continuous conversation*

## ✨ Features

* **Instant YouTube Processing:** Paste any valid YouTube URL to instantly fetch and process the closed captions.
* **Manual Transcript Fallback:** If YouTube blocks the automated scraper, a manual text-entry box appears so your workflow is never interrupted.
* **Continuous Chat History:** Functions like a modern messaging app, remembering previous questions and answers during your session.
* **Smart Context Retrieval:** Uses Meta's FAISS vector database to quickly find the exact moments in the transcript relevant to your question.
* **Powered by Gemini:** Utilizes Google's `gemini-2.5-flash` model for blazing-fast reasoning and generation.
* **Hallucination Prevention:** The LLM is strictly prompted to answer *only* from the provided transcript and will admit if it doesn't know the answer.

## 🛠️ Tech Stack

* **Frontend:** [Streamlit](https://streamlit.io/)
* **LLM Framework:** [LangChain](https://python.langchain.com/)
* **AI Models:** Google Gemini (`gemini-2.5-flash` & `gemini-embedding-2`)
* **Vector Store:** [FAISS](https://github.com/facebookresearch/faiss) (CPU)
* **Data Extraction:** `youtube-transcript-api`

## 🚀 Installation & Setup

Follow these steps to set up the YouTube RAG Chatbot on your local machine.

## 1. Set Up Your Project Folder
Create a new directory for your project and navigate into it:

```bash
mkdir youtube-rag-chatbot
cd youtube-rag-chatbot
```

## 2. Create a Virtual Environment (Recommended)
Isolating your dependencies ensures your project runs smoothly without conflicting with other Python packages on your system.

Create the virtual environment:
```bash
python -m venv venv
```

Activate the virtual environment:
* **Windows (Command Prompt):**
  ```cmd
  venv\Scripts\activate
  ```
* **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\activate
  ```
* **Mac/Linux:**
  ```bash
  source venv/bin/activate
  ```

## 3. Install Dependencies
With your virtual environment activated, install all the required packages:

```bash
pip install streamlit youtube-transcript-api langchain langchain-google-genai langchain-community faiss-cpu python-dotenv
```

## 4. Configure Environment Variables
Create a file named `.env` in the root of your project folder. This file will securely store your API credentials.

Add your Google Gemini API key to the `.env` file like this (do not use quotes around the key):

```env
GOOGLE_API_KEY=your_actual_api_key_here
```

## 5. Run the Application
Start the Streamlit server from your terminal:

```bash
streamlit run app.py
```

The application will automatically open in your default web browser at `http://localhost:8501`.