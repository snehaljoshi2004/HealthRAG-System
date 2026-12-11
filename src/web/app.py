# app.py
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session
from src.retrieval.retriever import HybridRetriever
from src.ingestion.ingestion import HealthcareDocumentIngestor
from src.generation.generator import AnswerGenerator, answer_question
import json
import markdown
import os
import secrets
import uuid
from werkzeug.utils import secure_filename
import tempfile
from pathlib import Path

# Templates and static files live in web/ at the project root (paths are relative to src/web/)
app = Flask(__name__, template_folder="../../web/templates", static_folder="../../web/static")
# Secret key signs the session cookie. Set FLASK_SECRET_KEY in .env to keep sessions
# across restarts; otherwise a random key is generated each time the app starts.
app.secret_key = os.getenv('FLASK_SECRET_KEY') or secrets.token_hex(32)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = tempfile.gettempdir()
app.config['ALLOWED_EXTENSIONS'] = {'pdf', 'md', 'txt', 'html'}

# Initialize RAG components
print("Loading RAG system...")
retriever = HybridRetriever()
ingestor = HealthcareDocumentIngestor(embeddings=retriever.embeddings)  # reuse the loaded model
generator = AnswerGenerator()  # connects to the LLM only when a question is asked
print("✅ RAG system ready!")

MAX_K = 10                 # most passages a single request may ask for
MAX_QUESTION_LENGTH = 1000  # characters

def parse_k(value, default=5):
    """Read the number of passages from user input; fall back to the default if it
    isn't a number, and keep it between 1 and MAX_K."""
    try:
        k = int(value)
    except (TypeError, ValueError):
        return default
    return max(1, min(k, MAX_K))

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        # Check if files were uploaded
        if 'files[]' not in request.files:
            flash('No files selected', 'error')
            return redirect(request.url)
        
        files = request.files.getlist('files[]')
        uploaded_files = []
        
        for file in files:
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                # Add timestamp to avoid duplicates
                unique_filename = f"{uuid.uuid4().hex}_{filename}"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
                file.save(filepath)
                uploaded_files.append(filepath)
        
        if uploaded_files:
            # Process and ingest documents
            flash(f'Uploaded {len(uploaded_files)} files. Processing...', 'info')
            
            all_chunks = []
            for filepath in uploaded_files:
                try:
                    if filepath.endswith('.pdf'):
                        chunks = ingestor.load_pdf(filepath)
                    elif filepath.endswith('.md'):
                        chunks = ingestor.load_markdown(filepath)
                    elif filepath.endswith(('.txt', '.html')):
                        chunks = ingestor.load_text(filepath)
                    
                    all_chunks.extend(chunks)
                    
                    # Clean up temp file
                    try:
                        os.remove(filepath)
                    except:
                        pass
                        
                except Exception as e:
                    flash(f'Error processing {os.path.basename(filepath)}: {str(e)}', 'error')
            
            if all_chunks:
                # Add to ChromaDB and rebuild BM25, so both searches find the new chunks
                added = retriever.add_documents(all_chunks)
                
                # Store info in session
                session['last_upload'] = {
                    'count': len(uploaded_files),
                    'chunks': added
                }
                
                if added:
                    skipped = len(all_chunks) - added
                    note = f' ({skipped} already in the index were skipped)' if skipped else ''
                    flash(f'✅ Successfully processed {len(uploaded_files)} files into {added} new chunks{note}!', 'success')
                else:
                    flash('These documents are already in the index, nothing new was added', 'info')
            else:
                flash('No content could be extracted from uploaded files', 'warning')
        
        return redirect(url_for('index'))
    
    return render_template('upload.html')

@app.route('/query', methods=['POST'])
def query():
    question = request.form.get('question', '').strip()[:MAX_QUESTION_LENGTH]
    if not question:
        flash('Please enter a question', 'error')
        return redirect(url_for('index'))
    k = parse_k(request.form.get('k'))
    
    # Retrieve passages, then generate a cited answer from them
    result = answer_question(retriever, generator, question, k=k)
    
    # Format passages for display
    formatted_results = []
    for s in result['sources']:
        score = s['score']  # cross-encoder relevance, 0 to 1
        if score > 0.7:
            score_class = "score-high"
        elif score > 0.3:
            score_class = "score-medium"
        else:
            score_class = "score-low"
            
        formatted_results.append({
            'number': s['number'],
            'cited': s['number'] in result['cited'],
            'score': f"{score:.4f}",
            'score_class': score_class,
            'source': s['source'],
            'source_type': s['source_type'],
            'is_uploaded': s['source_type'] == 'upload',
            'content': s['content'],
        })
    
    return render_template('results.html', 
                         question=question, 
                         answer=result['answer'],
                         answer_error=result['error'],
                         model=result['model'],
                         results=formatted_results,
                         result_count=len(formatted_results))

@app.route('/evaluate', methods=['GET'])
def evaluate():
    # Imported here so the rest of the app works even if the evaluation libraries (ragas) are missing
    from src.evaluation.evaluate_rag import RAGEvaluator
    evaluator = RAGEvaluator(retriever)
    
    # Run quick evaluation
    golden_data = evaluator.load_golden_dataset(sample_size=10)
    df, summary = evaluator.detailed_evaluation(golden_data)
    
    return render_template('evaluation.html', summary=summary)

@app.route('/api/query', methods=['POST'])
def api_query():
    """JSON API endpoint: the answer, the passages it cites, and all retrieved passages"""
    data = request.get_json(silent=True) or {}
    question = str(data.get('question', '')).strip()[:MAX_QUESTION_LENGTH]
    if not question:
        return jsonify({'error': 'Send JSON with a "question" field'}), 400
    k = parse_k(data.get('k'))
    
    result = answer_question(retriever, generator, question, k=k)
    for s in result['sources']:
        s['content'] = s['content'][:500]  # Limit content length
    return jsonify(result)

@app.route('/clear_uploads', methods=['POST'])
def clear_uploads():
    """Clear uploaded documents from session"""
    session.pop('last_upload', None)
    flash('Upload history cleared', 'info')
    return redirect(url_for('index'))

if __name__ == '__main__':
    # Debug mode is off by default: its interactive debugger lets anyone who can reach
    # the page run code, and its auto-reloader loads every model twice.
    # Set FLASK_DEBUG=1 in .env while developing. HOST=0.0.0.0 makes the app reachable
    # from other machines (needed in Docker); the default only allows this computer.
    app.run(
        debug=os.getenv('FLASK_DEBUG') == '1',
        host=os.getenv('HOST', '127.0.0.1'),
        port=int(os.getenv('PORT', 5000)),
    )