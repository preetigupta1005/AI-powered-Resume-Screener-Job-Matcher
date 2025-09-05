import pdfplumber
import spacy
try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    SENTENCE_TRANSFORMER_AVAILABLE = True
except ImportError:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    SENTENCE_TRANSFORMER_AVAILABLE = False

import numpy as np
import re

# Load spaCy model (you'll need to download it separately)
# Run: python -m spacy download en_core_web_sm
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Please install the spaCy English model: python -m spacy download en_core_web_sm")
    nlp = None

# Initialize sentence transformer model or TF-IDF as fallback
if SENTENCE_TRANSFORMER_AVAILABLE:
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
else:
    model = TfidfVectorizer()

def parse_resume(file):
    """
    Parse resume from PDF or TXT file and return raw text
    """
    if file.type == "application/pdf":
        # Parse PDF
        with pdfplumber.open(file) as pdf:
            text = ""
            for page in pdf.pages:
                text += page.extract_text() or ""
        return text
    elif file.type == "text/plain":
        # Parse TXT
        return file.read().decode("utf-8")
    else:
        raise ValueError("Unsupported file type. Please upload a PDF or TXT file.")

def extract_skills(text):
    """
    Extract skills from text using spaCy NER or keyword matching
    """
    if nlp is None:
        # Fallback to keyword-based skill extraction if spaCy is not available
        # This is a basic implementation - you might want to expand this list
        skill_keywords = [
            "python", "java", "javascript", "sql", "html", "css", "react", "node", "angular",
            "tensorflow", "pytorch", "machine learning", "deep learning", "data analysis",
            "project management", "communication", "leadership", "teamwork", "problem solving",
            "git", "docker", "kubernetes", "aws", "azure", "google cloud", "linux", "unix",
            "excel", "tableau", "power bi", "statistics", "mathematics", "research",
            "design", "ui", "ux", "testing", "debugging", "api", "rest", "graphql"
        ]
        
        # Normalize text for matching
        normalized_text = text.lower()
        found_skills = []
        
        for skill in skill_keywords:
            if skill.lower() in normalized_text:
                found_skills.append(skill)
        
        return list(set(found_skills))  # Remove duplicates
    
    # Use spaCy for NER-based skill extraction
    doc = nlp(text)
    
    # Extract entities that might be skills
    skills = []
    for ent in doc.ents:
        if ent.label_ in ["ORG", "PRODUCT", "GPE", "LANGUAGE", "TECH"]:
            skills.append(ent.text)
    
    # Also extract noun chunks that might be skills
    for chunk in doc.noun_chunks:
        if len(chunk.text.split()) <= 4:  # Limit to reasonable length
            skills.append(chunk.text)
    
    return list(set(skills))  # Remove duplicates

def get_embedding(text):
    """
    Generate embedding for text using sentence-transformers or TF-IDF as fallback
    """
    if SENTENCE_TRANSFORMER_AVAILABLE:
        return model.encode(text)
    else:
        # For TF-IDF, we'll return the vectorizer and let compute_similarity handle it
        return text

def compute_similarity(job_emb, resume_emb):
    """
    Compute cosine similarity between job and resume embeddings
    """
    if SENTENCE_TRANSFORMER_AVAILABLE:
        # Reshape embeddings to 2D arrays if they're 1D
        if len(job_emb.shape) == 1:
            job_emb = job_emb.reshape(1, -1)
        if len(resume_emb.shape) == 1:
            resume_emb = resume_emb.reshape(1, -1)
        
        # Compute cosine similarity
        similarity = cosine_similarity(job_emb, resume_emb)
        return similarity[0][0]
    else:
        # Use TF-IDF approach
        # Combine job and resume text for fitting
        combined_texts = [job_emb, resume_emb]
        tfidf_matrix = model.fit_transform(combined_texts)
        similarity = cosine_similarity(tfidf_matrix[0], tfidf_matrix[1])
        return similarity[0][0]

def extract_candidate_name(text):
    """
    Extract candidate name from resume text
    """
    # Simple approach: assume the first line or heading contains the name
    lines = text.split('\n')
    for line in lines[:5]:  # Check first 5 lines
        line = line.strip()
        # Skip lines that look like addresses, emails, or phone numbers
        if line and not re.match(r'.*@\w+|.*\d{3}.*\d{3}.*\d{4}|.*street|.*avenue|.*road', line.lower()):
            # Return first substantial line that doesn't look like contact info
            if len(line.split()) >= 2 and len(line) > 10:
                return line[:50]  # Limit name length
    return "Unknown Candidate"