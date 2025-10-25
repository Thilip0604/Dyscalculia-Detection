import streamlit as st
import time
from langchain_google_genai import GoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from chromadb import Client
import os
from datetime import datetime
import json
import pandas as pd
import matplotlib.pyplot as plt
import pyttsx3
from googletrans import Translator

# Initialize ChromaDB
chroma_client = Client()
COLLECTION_NAME = "dyscalculia_assessments"
try:
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
except:
    collection = chroma_client.create_collection(name=COLLECTION_NAME)

# Initialize Gemini
os.environ["GOOGLE_API_KEY"] = "AIzaSyDop636rfpiVr50jaRLUM34Ug0wQy5wH0o"
llm = GoogleGenerativeAI(model="gemini-2.0-flash-thinking-exp-01-21")

# Translator for multi-language support
translator = Translator()

# Supported languages
LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Tamil": "ta"
}

# Question generation prompt template (adaptive)
question_prompt = PromptTemplate(
    input_variables=["age", "gender", "difficulty", "language"],
    template="""
    Generate 1 age-appropriate math questions to assess Dyscalculia for a {gender} user aged {age}.
    Difficulty level: {difficulty}
    Language: {language}
    Questions should test:
    1. Number sense and counting
    2. Basic arithmetic
    3. Pattern recognition
    4. Time and money concepts
    5. Mental math ability
    6. Sequencing
    7. Word Problem
    8. Number Perception

    Format each question as: "Q: [question]|A: [answer]"
    Make sure questions are appropriate for the age group.
    Do not ask image based questions
    """
)

# Analysis prompt template
analysis_prompt = PromptTemplate(
    input_variables=["responses", "avg_time", "language"],
    template="""
    Analyze these test responses for potential Dyscalculia indicators:
    Response data: {responses}
    Average response time: {avg_time} seconds
    Language: {language}

    Consider: 1. Answer accuracy
    2. Response time patterns
    3. Types of errors made
    4. Consistency in performance

    Provide an assessment indicating likelihood of Dyscalculia and reasoning.
    Also, suggest personalized feedback and learning resources for improvement.
    """
)

def speak_text(text):
    """Text-to-speech for accessibility"""
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()

def translate_text(text, dest_lang):
    """Translate text to selected language"""
    if dest_lang == "en":
        return text
    try:
        translated = translator.translate(text, dest=dest_lang)
        return translated.text
    except Exception:
        return text

def generate_questions(age, gender, difficulty="medium", language="English"):
    """Generate questions using LangChain and Gemini"""
    question_chain = LLMChain(llm=llm, prompt=question_prompt)
    questions_raw = question_chain.run(age=age, gender=gender, difficulty=difficulty, language=language)
    qa_pairs = []
    for line in questions_raw.split('\n'):
        if line.startswith('Q:'):
            q, a = line.split('|')
            q = q.replace('Q:', '').strip()
            a = a.replace('A:', '').strip()
            qa_pairs.append((q, a))
    return qa_pairs

def analyze_responses(responses, avg_time, language="English"):
    """Analyze responses using LangChain and Gemini"""
    analysis_chain = LLMChain(llm=llm, prompt=analysis_prompt)
    analysis = analysis_chain.run(responses=str(responses), avg_time=avg_time, language=language)
    return analysis

def store_assessment(user_data, qa_responses):
    """Store assessment data in ChromaDB"""
    timestamp = datetime.now().isoformat()
    try:
        collection.add(
            documents=[str(qa_responses)],
            metadatas=[{
                "user_name": user_data["name"],
                "age": user_data["age"],
                "gender": user_data["gender"],
                "language": user_data["language"],
                "timestamp": timestamp
            }],
            ids=[f"assessment_{timestamp}"]
        )
    except Exception as e:
        st.error(f"Error storing assessment: {str(e)}")

def generate_report(user_data, responses, analysis, avg_time):
    """Generate a detailed report of the assessment"""
    report_data = {
        "User Information": {
            "Name": user_data["name"],
            "Age": user_data["age"],
            "Gender": user_data["gender"],
            "Language": user_data["language"],
            "Assessment Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        },
        "Assessment Results": {
            "Number of Questions": len(responses),
            "Average Response Time": f"{avg_time:.2f} seconds",
            "Question Details": []
        },
        "Analysis": analysis
    }
    for i, response in enumerate(responses, 1):
        report_data["Assessment Results"]["Question Details"].append({
            "Question Number": i,
            "Question": response["question"],
            "User's Answer": response["user_answer"],
            "Correct Answer": response["correct_answer"],
            "Time Taken": f"{response['time_taken']:.2f} seconds",
            "Correct": str(response["user_answer"].strip().lower() == response["correct_answer"].strip().lower())
        })
    return report_data

def plot_performance(responses, language="English"):
    """Plot user performance as a bar chart and pie chart"""
    questions = [f"Q{i+1}" for i in range(len(responses))]
    times = [r["time_taken"] for r in responses]
    correct = [r["user_answer"].strip().lower() == r["correct_answer"].strip().lower() for r in responses]

    # Bar chart for response times
    fig, ax1 = plt.subplots()
    ax1.bar(questions, times, color='skyblue')
    ax1.set_ylabel(translate_text('Time Taken (s)', LANGUAGES[language]))
    ax1.set_xlabel(translate_text('Questions', LANGUAGES[language]))
    ax1.set_title(translate_text('Response Time per Question', LANGUAGES[language]))

    for i, c in enumerate(correct):
        color = 'green' if c else 'red'
        ax1.text(i, times[i]+0.2, '✔' if c else '✖', color=color, ha='center', fontsize=14)

    st.pyplot(fig)

    # Pie chart for correct/incorrect answers
    fig2, ax2 = plt.subplots()
    labels = [translate_text('Correct', LANGUAGES[language]), translate_text('Incorrect', LANGUAGES[language])]
    sizes = [sum(correct), len(correct) - sum(correct)]
    colors = ['green', 'red']
    ax2.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    ax2.set_title(translate_text('Answer Accuracy', LANGUAGES[language]))
    st.pyplot(fig2)

def main():
    st.set_page_config(page_title="Dyscalculia Assessment Tool", layout="wide")
    st.title("Dyscalculia Assessment Tool")
    st.markdown("#### Early screening for math learning difficulties")

    # Accessibility options
    st.sidebar.header("Accessibility & Settings")
    tts_enabled = st.sidebar.checkbox("Enable Text-to-Speech (Questions)")
    font_size = st.sidebar.slider("Font Size", 12, 32, 16)
    theme = st.sidebar.selectbox("Color Theme", ["Default", "Dark", "Light"])
    language = st.sidebar.selectbox("Language", list(LANGUAGES.keys()))

    st.markdown(f"<style>body, .stApp {{ font-size: {font_size}px; }}</style>", unsafe_allow_html=True)
    if theme == "Dark":
        st.markdown("<style>body, .stApp { background-color: #222; color: #eee; }</style>", unsafe_allow_html=True)
    elif theme == "Light":
        st.markdown("<style>body, .stApp { background-color: #fff; color: #222; }</style>", unsafe_allow_html=True)

    # Initialize session state
    if 'questions' not in st.session_state:
        st.session_state.questions = None
    if 'responses' not in st.session_state:
        st.session_state.responses = []
    if 'current_question' not in st.session_state:
        st.session_state.current_question = 0
    if 'start_time' not in st.session_state:
        st.session_state.start_time = None
    if 'difficulty' not in st.session_state:
        st.session_state.difficulty = "medium"
    if 'language' not in st.session_state:
        st.session_state.language = language

    # User Information Collection
    if st.session_state.questions is None:
        with st.form("user_info"):
            name = st.text_input(translate_text("Name", LANGUAGES[language]))
            age = st.number_input(translate_text("Age", LANGUAGES[language]), min_value=5, max_value=100)
            gender = st.selectbox(translate_text("Gender", LANGUAGES[language]), ["Male", "Female", "Other"])
            difficulty = st.selectbox(translate_text("Question Difficulty", LANGUAGES[language]), ["easy", "medium", "hard"])
            submitted = st.form_submit_button(translate_text("Start Assessment", LANGUAGES[language]))
        if submitted and name and age:
            st.session_state.user_data = {
                "name": name,
                "age": age,
                "gender": gender,
                "language": language
            }
            st.session_state.difficulty = difficulty
            st.session_state.language = language
            st.session_state.questions = generate_questions(age, gender, difficulty, language)
            st.session_state.start_time = time.time()
            st.rerun()

    # Question Display and Response Collection
    if st.session_state.questions is not None:
        st.write(f"### {translate_text('Assessment Questions', LANGUAGES[language])}")
        st.write(translate_text("Please answer each question. Your response time will be recorded.", LANGUAGES[language]))

        if st.session_state.current_question < len(st.session_state.questions):
            question, correct_answer = st.session_state.questions[st.session_state.current_question]
            st.write(f"\n{translate_text('Question', LANGUAGES[language])} {st.session_state.current_question + 1}: {translate_text(question, LANGUAGES[language])}")

            # Accessibility: Text-to-Speech
            if tts_enabled:
                if st.button(translate_text("Read Question Aloud", LANGUAGES[language])):
                    speak_text(question)

            col1, col2 = st.columns([3, 1])
            with col1:
                answer = st.text_input(
                    translate_text("Your answer", LANGUAGES[language]),
                    key=f"q_{st.session_state.current_question}"
                )
            with col2:
                if st.button(translate_text("Submit Answer", LANGUAGES[language]), key=f"submit_{st.session_state.current_question}"):
                    if answer:
                        end_time = time.time()
                        response_time = end_time - st.session_state.start_time
                        st.session_state.responses.append({
                            "question": question,
                            "correct_answer": correct_answer,
                            "user_answer": answer,
                            "time_taken": response_time
                        })
                        # Adaptive: Increase difficulty if all previous answers are correct
                        if all(r["user_answer"].strip().lower() == r["correct_answer"].strip().lower() for r in st.session_state.responses):
                            st.session_state.difficulty = "hard"
                        elif any(r["user_answer"].strip().lower() != r["correct_answer"].strip().lower() for r in st.session_state.responses):
                            st.session_state.difficulty = "easy"
                        st.session_state.current_question += 1
                        st.session_state.start_time = time.time()
                        if st.session_state.current_question < len(st.session_state.questions):
                            st.rerun()

        # Show results after all questions are answered
        if st.session_state.current_question == len(st.session_state.questions):
            avg_time = sum(r["time_taken"] for r in st.session_state.responses) / len(st.session_state.responses)
            analysis = analyze_responses(st.session_state.responses, avg_time, language)
            store_assessment(st.session_state.user_data, {
                "responses": st.session_state.responses,
                "analysis": analysis,
                "avg_time": avg_time
            })
            st.write(f"### {translate_text('Assessment Results', LANGUAGES[language])}")
            st.write(translate_text(analysis, LANGUAGES[language]))
            st.write(f"#### {translate_text('Performance Visualization', LANGUAGES[language])}")
            plot_performance(st.session_state.responses, language)
            report_data = generate_report(st.session_state.user_data, st.session_state.responses, analysis, avg_time)
            col1, col2 = st.columns(2)
            with col1:
                json_report = json.dumps(report_data, indent=2)
                st.download_button(
                    label=translate_text("Download Report (JSON)", LANGUAGES[language]),
                    data=json_report,
                    file_name=f"dyscalculia_assessment_{st.session_state.user_data['name']}_{datetime.now().strftime('%Y%m%d')}.json",
                    mime="application/json"
                )
            with col2:
                df = pd.DataFrame(report_data["Assessment Results"]["Question Details"])
                csv = df.to_csv(index=False)
                st.download_button(
                    label=translate_text("Download Report (CSV)", LANGUAGES[language]),
                    data=csv,
                    file_name=f"dyscalculia_assessment_{st.session_state.user_data['name']}_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )
            if st.button(translate_text("Start New Assessment", LANGUAGES[language])):
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.rerun()

if __name__ == "__main__":
    main()