# app.py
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

# Initialize ChromaDB
chroma_client = Client()
COLLECTION_NAME = "dyscalculia_assessments"

# Get or create collection
try:
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
except:
    collection = chroma_client.create_collection(name=COLLECTION_NAME)

# Initialize Gemini
os.environ["GOOGLE_API_KEY"] = "AIzaSyDop636rfpiVr50jaRLUM34Ug0wQy5wH0o"
llm = GoogleGenerativeAI(model="gemini-2.0-flash-thinking-exp-01-21")

# Question generation prompt template
question_prompt = PromptTemplate(
    input_variables=["age", "gender"],
    template="""
    Generate 5 age-appropriate math questions to assess Dyscalculia for a {gender} user aged {age}.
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
    input_variables=["responses", "avg_time"],
    template="""
    Analyze these test responses for potential Dyscalculia indicators:
    Response data: {responses}
    Average response time: {avg_time} seconds
    
    Consider: 1. Answer accuracy
2. Response time patterns
3. Types of errors made
4. Consistency in performance
    
Provide an assessment indicating likelihood of Dyscalculia and reasoning.
    """
)

def generate_questions(age, gender):
    """Generate questions using LangChain and Gemini"""
    question_chain = LLMChain(llm=llm, prompt=question_prompt)
    questions_raw = question_chain.run(age=age, gender=gender)
    
    # Parse questions and answers
    qa_pairs = []
    for line in questions_raw.split('\n'):
        if line.startswith('Q:'):
            q, a = line.split('|')
            q = q.replace('Q:', '').strip()
            a = a.replace('A:', '').strip()
            qa_pairs.append((q, a))
    
    return qa_pairs

def analyze_responses(responses, avg_time):
    """Analyze responses using LangChain and Gemini"""
    analysis_chain = LLMChain(llm=llm, prompt=analysis_prompt)
    analysis = analysis_chain.run(responses=str(responses), avg_time=avg_time)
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
            "Assessment Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        },
        "Assessment Results": {
            "Number of Questions": len(responses),
            "Average Response Time": f"{avg_time:.2f} seconds",
            "Question Details": []
        },
        "Analysis": analysis
    }
    
    # Add detailed question responses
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

def main():
    st.title("Dyscalculia Assessment Tool")
    
    # Initialize session state for storing questions and responses
    if 'questions' not in st.session_state:
        st.session_state.questions = None
    if 'responses' not in st.session_state:
        st.session_state.responses = []
    if 'current_question' not in st.session_state:
        st.session_state.current_question = 0
    if 'start_time' not in st.session_state:
        st.session_state.start_time = None
    
    # User Information Collection
    if st.session_state.questions is None:
        with st.form("user_info"):
            name = st.text_input("Name")
            age = st.number_input("Age", min_value=5, max_value=100)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
            submitted = st.form_submit_button("Start Assessment")
        
        if submitted and name and age:
            st.session_state.user_data = {"name": name, "age": age, "gender": gender}
            st.session_state.questions = generate_questions(age, gender)
            st.session_state.start_time = time.time()
            st.rerun()
    
    # Question Display and Response Collection
    if st.session_state.questions is not None:
        st.write("### Assessment Questions")
        st.write("Please answer each question. Your response time will be recorded.")
        
        if st.session_state.current_question < len(st.session_state.questions):
            question, correct_answer = st.session_state.questions[st.session_state.current_question]
            st.write(f"\nQuestion {st.session_state.current_question + 1}: {question}")
            
            # Only show one question at a time
            col1, col2 = st.columns([3, 1])
            with col1:
                answer = st.text_input(
                    "Your answer",
                    key=f"q_{st.session_state.current_question}"
                )
            with col2:
                if st.button("Submit Answer", key=f"submit_{st.session_state.current_question}"):
                    if answer:
                        end_time = time.time()
                        response_time = end_time - st.session_state.start_time
                        
                        st.session_state.responses.append({
                            "question": question,
                            "correct_answer": correct_answer,
                            "user_answer": answer,
                            "time_taken": response_time
                        })
                        
                        st.session_state.current_question += 1
                        st.session_state.start_time = time.time()
                        
                        if st.session_state.current_question < len(st.session_state.questions):
                            st.rerun()
        
        # Show results after all questions are answered
        if st.session_state.current_question == len(st.session_state.questions):
            avg_time = sum(r["time_taken"] for r in st.session_state.responses) / len(st.session_state.responses)
            analysis = analyze_responses(st.session_state.responses, avg_time)
            
            # Store assessment data
            store_assessment(st.session_state.user_data, {
                "responses": st.session_state.responses,
                "analysis": analysis,
                "avg_time": avg_time
            })
            
            st.write("### Assessment Results")
            st.write(analysis)
            
            # Generate and offer report download
            report_data = generate_report(st.session_state.user_data, st.session_state.responses, analysis, avg_time)
            
            # Offer multiple download formats
            col1, col2 = st.columns(2)
            with col1:
                # JSON download
                json_report = json.dumps(report_data, indent=2)
                st.download_button(
                    label="Download Report (JSON)",
                    data=json_report,
                    file_name=f"dyscalculia_assessment_{st.session_state.user_data['name']}_{datetime.now().strftime('%Y%m%d')}.json",
                    mime="application/json"
                )
            
            with col2:
                # CSV download
                df = pd.DataFrame(report_data["Assessment Results"]["Question Details"])
                csv = df.to_csv(index=False)
                st.download_button(
                    label="Download Report (CSV)",
                    data=csv,
                    file_name=f"dyscalculia_assessment_{st.session_state.user_data['name']}_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )
            
            # Add reset button
            if st.button("Start New Assessment"):
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.rerun()

if __name__ == "__main__":
    main()