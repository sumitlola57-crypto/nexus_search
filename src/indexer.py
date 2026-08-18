# src/indexer.py
import os
import json
import time
import psutil
from collections import defaultdict
from src.preprocessor import preprocess_text
from src.file_reader import read_document

class IndexBuilder:
    def __init__(self, algorithm='spimi', block_size_mb=5):
        self.algorithm = algorithm
        self.block_size_bytes = block_size_mb * 1024 * 1024
        self.blocks_dir = 'data/blocks'
        self.final_dir = 'data/final_index'
        os.makedirs(self.blocks_dir, exist_ok=True)
        os.makedirs(self.final_dir, exist_ok=True)

    def build_index(self, corpus_dir, log_callback=None):
        self._clear_directories()
        start_time = time.time()
        process = psutil.Process(os.getpid())
        
        # Support TXT, PDF, and DOCX
        files = [f for f in os.listdir(corpus_dir) if f.endswith(('.txt', '.pdf', '.docx'))]
        
        if self.algorithm == 'spimi':
            self._run_spimi(files, corpus_dir, log_callback)
        else:
            self._run_bsbi(files, corpus_dir, log_callback)

        self._merge_blocks(log_callback)
        
        end_time = time.time()
        stats = {
            "time_taken": end_time - start_time,
            "peak_memory_mb": process.memory_info().rss / (1024 * 1024),
            "blocks_created": len([f for f in os.listdir(self.blocks_dir) if f.endswith('.json')])
        }
        return stats

    def _run_spimi(self, files, corpus_dir, log_callback):
        in_memory_block = defaultdict(list) 
        block_id = 0
        current_size = 0

        for doc_id, filename in enumerate(files):
            if log_callback: log_callback(f"Processing Doc {doc_id}: {filename}")
            
            filepath = os.path.join(corpus_dir, filename)
            text = read_document(filepath) # Use new file reader
            
            tokens = preprocess_text(text)
            term_freqs = defaultdict(int)
            for token in tokens:
                term_freqs[token] += 1

            for term, freq in term_freqs.items():
                in_memory_block[term].append((doc_id, freq))
                current_size += len(term) + 16 

            if current_size >= self.block_size_bytes:
                self._write_partial_index(in_memory_block, block_id, log_callback)
                in_memory_block.clear()
                block_id += 1
                current_size = 0

        if in_memory_block:
            self._write_partial_index(in_memory_block, block_id, log_callback)

    def _run_bsbi(self, files, corpus_dir, log_callback):
        in_memory_pairs = []
        block_id = 0

        for doc_id, filename in enumerate(files):
            if log_callback: log_callback(f"[BSBI] Parsing Doc {doc_id}: {filename}")
            filepath = os.path.join(corpus_dir, filename)
            text = read_document(filepath) # Use new file reader
            tokens = preprocess_text(text)
            
            for token in set(tokens):
                in_memory_pairs.append((token, doc_id))

            if len(in_memory_pairs) * 20 >= self.block_size_bytes: 
                in_memory_pairs.sort(key=lambda x: x[0]) 
                self._write_bsbi_block(in_memory_pairs, block_id, log_callback)
                in_memory_pairs = []
                block_id += 1

        if in_memory_pairs:
            in_memory_pairs.sort(key=lambda x: x[0])
            self._write_bsbi_block(in_memory_pairs, block_id, log_callback)

    def _write_partial_index(self, block_dict, block_id, log_callback):
        if log_callback: log_callback(f"-> Creating Block {block_id} (Partial Index)")
        sorted_dict = dict(sorted(block_dict.items()))
        filepath = os.path.join(self.blocks_dir, f"block_{block_id}.json")
        with open(filepath, 'w') as f:
            json.dump(sorted_dict, f)
        if log_callback: log_callback(f"-> Block {block_id} saved. Dict size: {len(sorted_dict)}")

    def _write_bsbi_block(self, pairs, block_id, log_callback):
        if log_callback: log_callback(f"-> [BSBI] Writing sorted Block {block_id}")
        filepath = os.path.join(self.blocks_dir, f"block_{block_id}.json")
        with open(filepath, 'w') as f:
            json.dump(pairs, f)

    def _merge_blocks(self, log_callback):
        if log_callback: log_callback("🔄 Starting Index Merging (K-Way Merge)...")
        final_dictionary = {}
        final_postings = defaultdict(list)
        term_id_counter = 0

        block_files = sorted([f for f in os.listdir(self.blocks_dir) if f.endswith('.json')])
        
        for b_file in block_files:
            filepath = os.path.join(self.blocks_dir, b_file)
            with open(filepath, 'r') as f:
                block_data = json.load(f)
            
            if isinstance(block_data, list):
                for term, doc_id in block_data:
                    if term not in final_dictionary:
                        final_dictionary[term] = term_id_counter
                        term_id_counter += 1
                    final_postings[final_dictionary[term]].append(doc_id)
            else:
                for term, postings in block_data.items():
                    if term not in final_dictionary:
                        final_dictionary[term] = term_id_counter
                        term_id_counter += 1
                    final_postings[final_dictionary[term]].extend(postings)

        with open(os.path.join(self.final_dir, 'dictionary.json'), 'w') as f:
            json.dump(final_dictionary, f)
        with open(os.path.join(self.final_dir, 'postings.json'), 'w') as f:
            json.dump(dict(final_postings), f)
            
        if log_callback: log_callback(f"✅ Merge Complete! Vocabulary Size: {len(final_dictionary)}")

    def _clear_directories(self):
        for d in [self.blocks_dir, self.final_dir]:
            for f in os.listdir(d):
                os.remove(os.path.join(d, f))