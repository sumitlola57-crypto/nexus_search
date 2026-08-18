import os
import json
import streamlit as st
import pandas as pd
from collections import Counter
from src.indexer import IndexBuilder
from src.query_engine import QueryEngine
from src.file_reader import read_document
from src.preprocessor import preprocess_text

# ==========================================
# 1. PAGE CONFIG & PREMIUM CSS
# ==========================================
st.set_page_config(page_title="Nexus Search Engine", layout="wide", page_icon="", initial_sidebar_state="expanded")

st.markdown("""
<style>
    /* Hide default Streamlit clutter */
    #MainMenu {visibility: hidden;} 
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Custom Scrollbar */
    ::-webkit-scrollbar {width: 8px; height: 8px;}
    ::-webkit-scrollbar-track {background: #0f172a;}
    ::-webkit-scrollbar-thumb {background: #334155; border-radius: 4px;}
    ::-webkit-scrollbar-thumb:hover {background: #475569;}

    /* Realistic Google-style Search Bar */
    .stTextInput > div > div > input {
        background-color: #1e293b;
        color: #f8fafc;
        border: 1px solid #334155;
        border-radius: 50px;
        padding: 15px 25px;
        font-size: 18px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
        transition: all 0.3s ease;
    }
    .stTextInput > div > div > input:focus {
        border-color: #6366f1;
        box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.3);
    }

    /* Glassmorphism Search Result Cards */
    .search-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(10px);
        border: 1px solid #334155;
        padding: 24px;
        border-radius: 16px;
        margin-bottom: 20px;
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .search-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
        border-color: #6366f1;
    }
    .search-title {color: #818cf8; font-size: 22px; margin: 0 0 8px 0; font-weight: 700;}
    .search-meta {color: #10b981; font-size: 14px; margin-bottom: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;}
    .search-snippet {color: #cbd5e1; font-size: 16px; line-height: 1.6; margin: 0;}

    /* Premium Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 12px 24px;
        font-weight: 600;
        font-size: 16px;
        box-shadow: 0 4px 6px -1px rgba(99, 102, 241, 0.4);
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 12px -2px rgba(99, 102, 241, 0.6);
    }

    /* Dataframe Styling */
    .dataframe {
        background-color: #1e293b;
        color: #e2e8f0;
        border-radius: 12px;
        overflow: hidden;
    }
</style>
""", unsafe_allow_html=True)

def ensure_dirs():
    for d in ['data/corpus', 'data/blocks', 'data/final_index']:
        os.makedirs(d, exist_ok=True)
ensure_dirs()

# ==========================================
# 2. BULLETPROOF NAVIGATION
# ==========================================
PAGE_UPLOAD = "📁 Document Upload"
PAGE_INDEX = "⚙️ Index Construction"
PAGE_SEARCH = "🔍 Search Engine"
PAGE_VIEW = "📑 Inverted Index View"
PAGE_DUMP = "🗂️ Full Index Dump"
PAGE_INSPECT = "🔬 Index Inspector"
PAGE_PERF = "📊 Performance Dashboard"

# Professional Header
st.markdown("""
<div style="text-align: center; margin-bottom: 30px; padding: 20px 0; border-bottom: 1px solid #334155;">
    <h1 style="font-size: 3rem; margin: 0; background: linear-gradient(90deg, #818cf8, #34d399); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-weight: 800;">
        🔍 NEXUS SEARCH
    </h1>
    <p style="color: #94a3b8; font-size: 1.1rem; margin-top: 10px;">Enterprise-Grade Information Retrieval System</p>
</div>
""", unsafe_allow_html=True)

st.sidebar.title("🧭 Navigation")
st.sidebar.markdown("---")

page = st.sidebar.radio("Go to", [
    PAGE_UPLOAD, PAGE_INDEX, PAGE_SEARCH, 
    PAGE_VIEW, PAGE_DUMP, PAGE_INSPECT, PAGE_PERF
], index=2)

# ==========================================
# 3. TAB LOGIC
# ==========================================

# --- TAB 1: UPLOAD ---
if page == PAGE_UPLOAD:
    st.header("📁 Document Ingestion")
    st.markdown("Upload your knowledge base. Supported formats: `.txt`, `.pdf`, `.docx`")
    
    uploaded_files = st.file_uploader("Drag & drop files here", accept_multiple_files=True, type=['txt', 'pdf', 'docx'], label_visibility="collapsed")
    
    if uploaded_files:
        for file in uploaded_files:
            file_path = os.path.join('data/corpus', file.name)
            with open(file_path, 'wb') as f:
                f.write(file.getbuffer())
        st.success(f"✅ Successfully ingested {len(uploaded_files)} files!")
        st.rerun()

    st.markdown("---")
    col1, col2 = st.columns(2)
    files = [f for f in os.listdir('data/corpus') if f.endswith(('.txt', '.pdf', '.docx'))]
    with col1: st.metric("Total Documents", len(files))
    with col2: 
        total_size = sum(os.path.getsize(os.path.join('data/corpus', f)) for f in files)
        st.metric("Total Corpus Size", f"{total_size / 1024:.2f} KB")

    if files:
        df = pd.DataFrame({"Filename": files, "Type": [os.path.splitext(f)[1].upper() for f in files]})
        st.dataframe(df, use_container_width=True, hide_index=True)

# --- TAB 2: INDEX CONSTRUCTION ---
elif page == PAGE_INDEX:
    st.header("⚙️ Index Construction Pipeline")
    col1, col2 = st.columns(2)
    with col1: algo = st.selectbox("Select Algorithm", ["spimi", "bsbi"])
    with col2: block_size = st.slider("Block Size Limit (MB)", 1, 50, 5)

    if st.button("🚀 Start Indexing Pipeline", use_container_width=True):
        files = [f for f in os.listdir('data/corpus') if f.endswith(('.txt', '.pdf', '.docx'))]
        if not files: st.error("⚠️ Please upload documents first!")
        else:
            log_container = st.container(border=True)
            logs = []
            def log_callback(message):
                logs.append(message)
                log_container.code("\n".join(logs[-10:]), language="bash") 

            with st.spinner(f"Building index using {algo.upper()}..."):
                builder = IndexBuilder(algorithm=algo, block_size_mb=block_size)
                stats = builder.build_index('data/corpus', log_callback=log_callback)
            st.success("✅ Indexing Complete!")
            m1, m2, m3 = st.columns(3)
            m1.metric("Time Taken", f"{stats['time_taken']:.2f}s")
            m2.metric("Peak Memory", f"{stats['peak_memory_mb']:.2f}MB")
            m3.metric("Blocks Created", stats['blocks_created'])

# --- TAB 3: SEARCH ENGINE ---
elif page == PAGE_SEARCH:
    if not os.path.exists('data/final_index/dictionary.json'):
        st.warning("️ **No index found.** Build it in the Index Construction tab.")
    else:
        query = st.text_input("", placeholder="Search the corpus...", label_visibility="collapsed")
        if query:
            try:
                engine = QueryEngine()
                with st.spinner("Searching..."):
                    results = engine.search(query, top_k=10)
                if not results:
                    st.info("No results found.")
                else:
                    st.caption(f"Found {len(results)} results")
                    for i, res in enumerate(results):
                        st.markdown(f"""
                        <div class="search-card">
                            <div class="search-title">{i+1}. {res['filename']}</div>
                            <div class="search-meta">BM25 Relevance Score: {res['score']}</div>
                            <p class="search-snippet">{res['snippet']}</p>
                        </div>""", unsafe_allow_html=True)
            except Exception as e: st.error(f"Error: {e}")

# --- TAB 4: INVERTED INDEX VIEW ---
elif page == PAGE_VIEW:
    st.header(" Inverted Index Visualization")
    
    if not os.path.exists('data/final_index/dictionary.json'):
        st.warning("⚠️ Please build the index first.")
    else:
        with open('data/final_index/dictionary.json', 'r') as f: dictionary = json.load(f)
        with open('data/final_index/postings.json', 'r') as f: postings = json.load(f)

        tab_global, tab_doc = st.tabs(["🌐 Global Index (Term -> Docs)", "📄 Document Index (Doc -> Terms)"])

        with tab_global:
            st.metric("Total Unique Terms", len(dictionary))
            search_term = st.text_input("Search for a term:", placeholder="e.g., machine", key="global_search")
            
            if search_term:
                processed = preprocess_text(search_term)
                if processed:
                    term = processed[0]
                    if term in dictionary:
                        term_id = dictionary[term]
                        post_list = postings.get(str(term_id), [])
                        st.success(f"✅ Found term: **{term}** (ID: {term_id})")
                        post_df = pd.DataFrame(post_list, columns=["Doc ID", "Term Frequency"])
                        st.dataframe(post_df, use_container_width=True, hide_index=True)

        with tab_doc:
            files = [f for f in os.listdir('data/corpus') if f.endswith(('.txt', '.pdf', '.docx'))]
            if not files: st.info("No documents uploaded yet.")
            else:
                selected_file = st.selectbox("Choose a document:", files, key="doc_index_select")
                if selected_file:
                    filepath = os.path.join('data/corpus', selected_file)
                    text = read_document(filepath)
                    tokens = preprocess_text(text)
                    local_tf = Counter(tokens)
                    
                    table_data = []
                    for term, tf in local_tf.items():
                        if term in dictionary:
                            term_id = dictionary[term]
                            df = len(postings.get(str(term_id), []))
                            table_data.append({"Term": term, "Term ID": term_id, "Global Doc Freq (df)": df, "Local Term Freq (tf)": tf})
                    
                    if table_data:
                        table_data.sort(key=lambda x: x["Local Term Freq (tf)"], reverse=True)
                        st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)

# --- TAB 5: FULL INDEX DUMP ---
elif page == PAGE_DUMP:
    st.header("🗂️ Complete Inverted Index (All Documents)")
    
    if not os.path.exists('data/final_index/dictionary.json'):
        st.warning("⚠️ Please build the index first.")
    else:
        with open('data/final_index/dictionary.json', 'r') as f: dictionary = json.load(f)
        with open('data/final_index/postings.json', 'r') as f: postings = json.load(f)

        st.metric("Total Vocabulary Size", len(dictionary))
        
        index_data = []
        for term, term_id in dictionary.items():
            post_list = postings.get(str(term_id), [])
            index_data.append({"Term": term, "Term ID": term_id, "Doc Frequency (df)": len(post_list), "Posting List": str(post_list)})
            
        df_full = pd.DataFrame(index_data).sort_values(by="Term ID")
        st.dataframe(df_full, use_container_width=True, hide_index=True, height=600)
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        csv = df_full.to_csv(index=False).encode('utf-8')
        with col1: st.download_button(label="📥 Download as CSV", data=csv, file_name='full_inverted_index.csv', mime='text/csv', use_container_width=True)
        json_data = json.dumps({"dictionary": dictionary, "postings": postings}, indent=4)
        with col2: st.download_button(label="📥 Download as JSON", data=json_data, file_name='full_inverted_index.json', mime='application/json', use_container_width=True)

# --- TAB 6: INDEX INSPECTOR ---
elif page == PAGE_INSPECT:
    st.header("🔬 Inverted Index Inspector")
    if not os.path.exists('data/final_index/dictionary.json'):
        st.warning("⚠️ Build the index first.")
    else:
        with open('data/final_index/dictionary.json', 'r') as f: dictionary = json.load(f)
        with open('data/final_index/postings.json', 'r') as f: postings = json.load(f)

        st.metric("Global Vocabulary Size", len(dictionary))
        search_term = st.text_input("Search for a term:", placeholder="e.g., algorithm", key="term_search")
        
        if search_term:
            processed = preprocess_text(search_term)
            if processed:
                term = processed[0] 
                if term in dictionary:
                    term_id = dictionary[term]
                    post_list = postings.get(str(term_id), [])
                    st.success(f"Found term: **{term}** (ID: {term_id})")
                    st.markdown(f"**Document Frequency (df):** {len(post_list)}")
                    st.code(str(post_list[:20]) + ("..." if len(post_list) > 20 else ""), language="json")

# --- TAB 7: PERFORMANCE DASHBOARD ---
elif page == PAGE_PERF:
    st.header(" Algorithm Performance Benchmark")
    files = [f for f in os.listdir('data/corpus') if f.endswith(('.txt', '.pdf', '.docx'))]
    if not files: st.error("Upload documents first!")
    else:
        if st.button("Run Benchmark Comparison", use_container_width=True):
            progress = st.progress(0)
            progress.progress(25, text="Running SPIMI...")
            spimi_stats = IndexBuilder(algorithm='spimi').build_index('data/corpus')
            progress.progress(75, text="Running BSBI...")
            bsbi_stats = IndexBuilder(algorithm='bsbi').build_index('data/corpus')
            progress.progress(100, text="Complete!")
            
            df = pd.DataFrame({
                "Metric": ["Time (s)", "Memory (MB)", "Blocks"],
                "SPIMI": [spimi_stats['time_taken'], spimi_stats['peak_memory_mb'], spimi_stats['blocks_created']],
                "BSBI": [bsbi_stats['time_taken'], bsbi_stats['peak_memory_mb'], bsbi_stats['blocks_created']]
            })
            col1, col2 = st.columns(2)
            with col1: st.dataframe(df, hide_index=True, use_container_width=True)
            with col2: st.bar_chart(df.set_index("Metric"))

# Professional Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #64748b; padding: 20px 0;">
    <p style="margin: 0;">Built with Python, Streamlit, and Advanced Information Retrieval Algorithms (BSBI/SPIMI/BM25)</p>
</div>
""", unsafe_allow_html=True)