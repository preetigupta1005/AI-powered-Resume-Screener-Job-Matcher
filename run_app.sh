#!/bin/bash

echo "Installing required packages..."
pip install -r requirements.txt

echo "Downloading spaCy English model..."
python -m spacy download en_core_web_sm

echo "Starting the application..."
streamlit run app.py