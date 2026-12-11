# app.py
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session
from src.retrieval.retriever import HybridRetriever
from src.ingestion.ingestion import HealthcareDocumentIngestor
from src.generation.generator import AnswerGenerator, answer_question
import hashlib
import json
import os
import secrets
import uuid
from werkzeug.utils import secure_filename

# Templates and static files live in web/ at the project root (paths are relative to src/web/)
app = Flask(__name__, template_folder="../../web/templates", static_folder="../../web/static")
# Secret key signs the session cookie. Set FLASK_SECRET_KEY in .env to keep sessions
# across restarts; otherwise a random key is generated each time the app starts.
app.secret_key = os.getenv('FLASK_SECRET_KEY') or secrets.token_hex(32)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
# Uploaded files are kept here, so re-running ingestion includes them (ignored by Git)
app.config['UPLOAD_FOLDER'] = os.path.join('data', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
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
        all_chunks = []
        processed = 0
        
        for file in files:
            if not (file and allowed_file(file.filename)):
                if file and file.filename:
                    flash(f'Skipped {file.filename}: only PDF, Markdown, TXT and HTML files are supported', 'warning')
                continue
            
            filename = secure_filename(file.filename)
            content = file.read()
            # Name the stored file after its content, so the same file uploaded twice is kept once
            stored_name = f"{hashlib.sha256(content).hexdigest()[:12]}_{filename}"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], stored_name)
            with open(filepath, 'wb') as f:
                f.write(content)
            
            try:
                documents = ingestor.load_file(filepath, display_name=filename, uploaded=True)
            except Exception as e:
                os.remove(filepath)
                flash(f'Could not read {filename}: {e}', 'error')
                continue
            
            if not documents:
                os.remove(filepath)
                flash(f'No text found in {filename} (it is empty, or a scanned PDF without a text layer)', 'warning')
                continue
            
            all_chunks.extend(ingestor.chunk_documents(documents))
            processed += 1
        
        if all_chunks:
            # Add to ChromaDB and rebuild BM25, so both searches find the new chunks
            added = retriever.add_documents(all_chunks)
            
            # Store info in session
            session['last_upload'] = {
                'count': processed,
                'chunks': added
            }
            
            if added:
                skipped = len(all_chunks) - added
                note = f' ({skipped} already in the index were skipped)' if skipped else ''
                flash(f'✅ Successfully processed {processed} files into {added} new chunks{note}!', 'success')
            else:
                flash('These documents are already in the index, nothing new was added', 'info')
        elif not files or not any(f.filename for f in files):
            flash('No files selected', 'error')
        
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
    """Show the latest saved benchmark (run: python -m src.evaluation.benchmark)"""
    summary_path = os.path.join('eval_results', 'benchmark_summary.json')
    summary = None
    if os.path.exists(summary_path):
        with open(summary_path, encoding='utf-8') as f:
            summary = json.load(f)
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

@app.errorhandler(413)
def file_too_large(error):
    """Uploads over MAX_CONTENT_LENGTH: show a message instead of a bare error page"""
    limit_mb = app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)
    flash(f'Upload too large: the limit is {limit_mb} MB per upload', 'error')
    return redirect(url_for('upload'))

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