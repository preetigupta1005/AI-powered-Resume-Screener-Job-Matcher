import streamlit as st
import pandas as pd
import numpy as np
from utils import parse_resume, extract_skills, get_embedding, compute_similarity, extract_candidate_name
import time

# Set up the Streamlit app
st.set_page_config(
    page_title="AI Resume Screener & Job Matcher",
    page_icon="📄",
    layout="wide"
)

if st.sidebar.button("🔄 Clear Cache"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.success("Cache Cleared!")

# Custom CSS for better styling
st.markdown("""
    <style>
    .stApp {
        background-color: #f5f7fa;
    }
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
        text-align: center;
    }
    .result-card {
        background: white;
        border-radius: 10px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .match-score-high {
        color: #00b894;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .match-score-medium {
        color: #fdcb6e;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .match-score-low {
        color: #e17055;
        font-weight: bold;
        font-size: 1.5rem;
    }
    .skill-matched {
        background-color: #d1f2eb;
        padding: 0.2rem 0.5rem;
        border-radius: 15px;
        margin: 0.2rem;
        display: inline-block;
    }
    .skill-missing {
        background-color: #fadbd8;
        padding: 0.2rem 0.5rem;
        border-radius: 15px;
        margin: 0.2rem;
        display: inline-block;
    }
    </style>
""", unsafe_allow_html=True)

# Main header
st.markdown("<div class='main-header'><h1>📄 AI Resume Screener & Job Matcher</h1><p>Match resumes to job descriptions with AI-powered insights</p></div>", unsafe_allow_html=True)

# Create tabs for job description and resume upload
tab1, tab2 = st.tabs(["📝 Job Description", "📂 Upload Resumes"])

# Initialize session state
if 'job_description' not in st.session_state:
    st.session_state.job_description = ""
if 'job_skills' not in st.session_state:
    st.session_state.job_skills = []
if 'job_embedding' not in st.session_state:
    st.session_state.job_embedding = None
if 'results' not in st.session_state:
    st.session_state.results = []

# Job Description Tab
with tab1:
    st.header("Enter Job Description")
    job_desc = st.text_area(
        "Paste the job description here:",
        height=300,
        placeholder="Enter the full job description including required skills, qualifications, and responsibilities..."
    )
    
    if st.button("Process Job Description", type="primary"):
        if job_desc.strip():
            st.session_state.job_description = job_desc
            with st.spinner("Extracting skills from job description..."):
                st.session_state.job_skills = extract_skills(job_desc)
                st.session_state.job_embedding = get_embedding(job_desc)
            
            st.success("Job description processed successfully!")
            st.subheader("Key Skills Required:")
            cols = st.columns(4)
            for i, skill in enumerate(st.session_state.job_skills):
                cols[i % 4].markdown(f"<div class='skill-matched'>{skill}</div>", unsafe_allow_html=True)
        else:
            st.warning("Please enter a job description")

# Resume Upload Tab
with tab2:
    st.header("Upload Candidate Resumes")
    
    uploaded_files = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="You can upload multiple resumes at once"
    )
    
    if st.button("Screen Resumes", type="primary") and uploaded_files:
        if not st.session_state.job_description:
            st.error("Please enter and process a job description first!")
        else:
            # Process resumes
            results = []
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, file in enumerate(uploaded_files):
                status_text.text(f"Processing {file.name}... ({i+1}/{len(uploaded_files)})")
                progress_bar.progress((i+1)/len(uploaded_files))
                
                try:
                    # Parse resume
                    resume_text = parse_resume(file)
                    
                    # Extract candidate name
                    candidate_name = extract_candidate_name(resume_text)
                    
                    # Extract skills
                    resume_skills = extract_skills(resume_text)
                    
                    # Get embedding
                    resume_embedding = get_embedding(resume_text)
                    
                    # Compute similarity
                    similarity_score = compute_similarity(
                        st.session_state.job_embedding, 
                        resume_embedding
                    )
                    
                    # Skill gap analysis
                    matched_skills = list(set(st.session_state.job_skills) & set(resume_skills))
                    missing_skills = list(set(st.session_state.job_skills) - set(resume_skills))
                    
                    # Store results
                    results.append({
                        "candidate_name": candidate_name,
                        "file_name": file.name,
                        "match_score": round(similarity_score * 100, 2),
                        "matched_skills": matched_skills,
                        "missing_skills": missing_skills,
                        "resume_text": resume_text
                    })
                except Exception as e:
                    st.error(f"Error processing {file.name}: {str(e)}")
            
            # Sort results by match score
            results.sort(key=lambda x: x["match_score"], reverse=True)
            st.session_state.results = results
            
            progress_bar.empty()
            status_text.empty()
            st.success(f"Processed {len(results)} resumes successfully!")
    
    # Display results
    if st.session_state.results:
        st.header("Match Results")
        st.subheader(f"Job: {st.session_state.job_skills[:5]}...")
        
        # Create results dataframe for table display
        df_data = []
        for result in st.session_state.results:
            df_data.append({
                "Candidate": result["candidate_name"],
                "Match Score": f"{result['match_score']}%",
                "Matched Skills": len(result["matched_skills"]),
                "Missing Skills": len(result["missing_skills"])
            })
        
        # Display results table
        df = pd.DataFrame(df_data)
        st.dataframe(df, use_container_width=True)
        
        # Detailed results
        st.subheader("Detailed Results")
        for i, result in enumerate(st.session_state.results):
            score_class = "match-score-high" if result['match_score'] >= 70 else "match-score-medium" if result['match_score'] >= 40 else "match-score-low"
            
            with st.expander(f"{result['candidate_name']} - Match Score: {result['match_score']}%", expanded=i==0):
                col1, col2, col3 = st.columns(3)
                col1.metric("Match Score", f"{result['match_score']}%", "")
                col2.metric("Matched Skills", len(result['matched_skills']))
                col3.metric("Missing Skills", len(result['missing_skills']))
                
                # Skills analysis
                st.subheader("Skills Analysis")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**✅ Matched Skills:**")
                    if result['matched_skills']:
                        for skill in result['matched_skills']:
                            st.markdown(f"<div class='skill-matched'>{skill}</div>", unsafe_allow_html=True)
                    else:
                        st.info("No matching skills found")
                
                with col2:
                    st.markdown("**❌ Missing Skills:**")
                    if result['missing_skills']:
                        for skill in result['missing_skills']:
                            st.markdown(f"<div class='skill-missing'>{skill}</div>", unsafe_allow_html=True)
                    else:
                        st.info("All required skills are present!")
                
                # Full resume text
                if st.button("View Full Resume Text", key=f"view_text_{i}"):
                    st.text_area("Resume Content", result['resume_text'], height=300, label_visibility="collapsed")

# Sidebar with instructions
with st.sidebar:
    st.header("About This Tool")
    st.markdown("""
    This AI-powered resume screener helps you:
    - Match resumes to job descriptions
    - Identify skill gaps
    - Rank candidates by relevance
    
    **How to use:**
    1. Enter the job description in the first tab
    2. Upload candidate resumes in the second tab
    3. Click "Screen Resumes" to process
    4. View ranked results with detailed analysis
    """)
    
    st.header("Technology Stack")
    st.markdown("""
    - **Streamlit**: Web interface
    - **pdfplumber**: PDF parsing
    - **spaCy**: NLP processing
    - **sentence-transformers**: Semantic matching
    - **scikit-learn**: Similarity computation
    """)
    
    st.info("Note: For best results, ensure resumes are well-formatted with clear sections for skills, experience, and education.")