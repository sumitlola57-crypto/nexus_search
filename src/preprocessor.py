# src/preprocessor.py
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download necessary NLTK data (runs only once)
nltk.download('stopwords', quiet=True)

# Initialize tools
STOP_WORDS = set(stopwords.words('english'))
STEMMER = PorterStemmer()

def preprocess_text(text):
    """
    Cleans raw text: lowercases, tokenizes, removes stop words, and stems.
    """
    if not text:
        return []
        
    # 1. Lowercase
    text = text.lower()
    
    # 2. Tokenize (extract only alphanumeric words using Regex - faster than NLTK)
    tokens = re.findall(r'\b[a-z0-9]+\b', text)
    
    # 3. Remove stop words and apply stemming
    processed_tokens = [
        STEMMER.stem(token) 
        for token in tokens 
        if token not in STOP_WORDS and len(token) > 1
    ]
    
    return processed_tokens