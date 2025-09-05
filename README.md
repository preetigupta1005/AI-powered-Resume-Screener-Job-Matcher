# AI Resume Screener & Job Matcher

An intelligent resume screening application that matches candidate resumes to job descriptions using AI-powered semantic analysis.

## Features

- Parse PDF and TXT resume files
- Extract skills from both job descriptions and resumes
- Compute semantic similarity using sentence transformers (with TF-IDF fallback)
- Rank candidates by match score
- Identify skill gaps between job requirements and candidate profiles
- User-friendly Streamlit interface

## Prerequisites

- Python 3.7 or higher
- pip (Python package installer)

## Installation

1. Clone or download this repository

2. Navigate to the project directory:
   ```bash
   cd ai-resume-screener
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

4. Download the spaCy English language model:
   ```bash
   python -m spacy download en_core_web_sm
   ```

## Usage

1. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

2. The application will open in your default web browser. If not, navigate to `http://localhost:8501`

3. Using the application:
   - Enter the job description in the "Job Description" tab
   - Upload candidate resumes (PDF or TXT) in the "Upload Resumes" tab
   - Click "Screen Resumes" to process and rank candidates
   - View detailed results and skill gap analysis

## How It Works

1. **Text Processing**: The application uses spaCy for Named Entity Recognition (NER) to extract skills from both job descriptions and resumes. It also has a fallback keyword-based approach if spaCy is not available.

2. **Semantic Matching**: Using the `sentence-transformers/all-MiniLM-L6-v2` model, the application generates embeddings for both the job description and each resume, then computes cosine similarity to determine match scores. If sentence-transformers is not available, it falls back to TF-IDF with cosine similarity.

3. **Skill Gap Analysis**: The application compares the skills extracted from the job description with those found in each resume to identify matched and missing skills.

## File Structure

```
├── app.py              # Main Streamlit application
├── utils.py            # Helper functions for parsing, NLP, and similarity computation
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

## Customization

You can customize the skill extraction by modifying the `skill_keywords` list in the `extract_skills` function in `utils.py`.

## Dependencies

- streamlit: Web application framework
- pdfplumber: PDF text extraction
- spacy: Natural language processing
- sentence-transformers: Semantic text embeddings (optional, with TF-IDF fallback)
- scikit-learn: Cosine similarity computation
- pandas: Data handling
- numpy: Numerical computing

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.