# src/query_engine.py
import os
import json
import math
from src.preprocessor import preprocess_text
from src.file_reader import read_document

class QueryEngine:
    def __init__(self, index_dir='data/final_index', corpus_dir='data/corpus'):
        self.index_dir = index_dir
        self.corpus_dir = corpus_dir
        self.dictionary = {}
        self.postings = {}
        self.doc_count = 0
        self.doc_names = []
        self.doc_lengths = {}
        self.avgdl = 0  
        
        # BM25 parameters
        self.k1 = 1.5  
        self.b = 0.75  
        
        self._load_index()

    def _load_index(self):
        with open(os.path.join(self.index_dir, 'dictionary.json'), 'r') as f:
            self.dictionary = json.load(f)
        with open(os.path.join(self.index_dir, 'postings.json'), 'r') as f:
            raw_postings = json.load(f)
            self.postings = {int(k): v for k, v in raw_postings.items()}

        self.doc_names = sorted([f for f in os.listdir(self.corpus_dir) if f.endswith(('.txt', '.pdf', '.docx'))])
        self.doc_count = len(self.doc_names)
        
        total_length = 0
        for doc_id, filename in enumerate(self.doc_names):
            filepath = os.path.join(self.corpus_dir, filename)
            text = read_document(filepath)
            tokens = preprocess_text(text)
            length = len(tokens)
            self.doc_lengths[doc_id] = length
            total_length += length
            
        self.avgdl = total_length / self.doc_count if self.doc_count > 0 else 1

    def search(self, query_string, top_k=5):
        query_tokens = preprocess_text(query_string)
        if not query_tokens:
            return []

        scores = {}

        for token in set(query_tokens):
            if token not in self.dictionary:
                continue

            term_id = self.dictionary[token]
            posting_list = self.postings.get(term_id, [])
            
            df = len(posting_list)
            # BM25 IDF
            idf = math.log((self.doc_count - df + 0.5) / (df + 0.5) + 1)

            for item in posting_list:
                # Handle both [doc_id, tf] pairs and simple [doc_id] lists
                if isinstance(item, (list, tuple)):
                    doc_id, tf = item
                else:
                    doc_id = item
                    tf = 1  # Default frequency if not stored
                
                doc_len = self.doc_lengths[doc_id]
                # BM25 TF calculation
                tf_norm = (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * (doc_len / self.avgdl)))
                
                score = idf * tf_norm
                
                if doc_id in scores:
                    scores[doc_id] += score
                else:
                    scores[doc_id] = score

        ranked_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        results = []
        for doc_id, score in ranked_docs:
            filename = self.doc_names[doc_id]
            snippet = self._get_snippet(filename, query_string)
            results.append({"filename": filename, "score": round(score, 4), "snippet": snippet})
            
        return results

    def _get_snippet(self, filename, query, window=60):
        text = read_document(os.path.join(self.corpus_dir, filename)).replace('\n', ' ')
        words = query.lower().split()
        lower_text = text.lower()
        idx = -1
        for w in words:
            idx = lower_text.find(w)
            if idx != -1: break
            
        if idx == -1: return text[:150] + "..."
        start = max(0, idx - window)
        end = min(len(text), idx + window)
        return "..." + text[start:end].strip() + "..."