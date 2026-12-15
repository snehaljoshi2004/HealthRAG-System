# app.py
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session
from src.retrieval.retriever import HybridRetriever
from src.ingestion.ingestion import HealthcareDocumentIngestor
from src.generation.generator import AnswerGenerator, answer_question
from datetime import datetime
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
# Demo mode (DEMO_MODE=1, for the public online demo): uploads are turned off, because
# on a shared server every visitor's uploads would land in the same index that
# everyone searches, and strangers could fill the disk or the LLM quota.
DEMO_MODE = os.getenv('DEMO_MODE') == '1'

@app.context_processor
def inject_demo_mode():
    """Make demo_mode available in every template"""
    return {'demo_mode': DEMO_MODE}

# Uploaded files are kept here, so re-running ingestion includes them (ignored by Git)
app.config['UPLOAD_FOLDER'] = os.path.join('data', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
app.config['ALLOWED_EXTENSIONS'] = {'pdf', 'md', 'txt', 'html'}

# Initialize RAG components
print("Loading RAG system...")
retriever = HybridRetriever()
ingestor = HealthcareDocumentIngestor(embeddings=retriever.embeddings,  # reuse the loaded model
                                      embedding_model=retriever.embedding_model)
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
    # Documents uploaded through the app (kept in data/uploads)
    uploaded_count = len(os.listdir(app.config['UPLOAD_FOLDER']))
    return render_template('index.html', uploaded_count=uploaded_count)

def list_uploads():
    """Uploaded documents on this machine, newest first, with their chunk counts"""
    folder = app.config['UPLOAD_FOLDER']
    chunk_counts = retriever.uploaded_chunk_counts()
    uploads = []
    for stored_name in os.listdir(folder):
        path = os.path.join(folder, stored_name)
        modified = os.path.getmtime(path)
        uploads.append({
            'stored_name': stored_name,
            'name': ingestor.upload_display_name(stored_name),
            'type': os.path.splitext(stored_name)[1].lstrip('.').upper(),
            'size_kb': os.path.getsize(path) / 1024,
            'modified': modified,
            'uploaded': datetime.fromtimestamp(modified).strftime('%d %b %Y, %H:%M'),
            'chunks': chunk_counts.get(stored_name, 0),
        })
    return sorted(uploads, key=lambda u: u['modified'], reverse=True)  # by time, not by the date text

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        if DEMO_MODE:
            flash('Uploads are turned off in the online demo', 'warning')
            return redirect(url_for('upload'))
        
        # Check if files were uploaded
        if 'files[]' not in request.files:
            flash('No files selected', 'error')
            return redirect(request.url)
        
        files = [f for f in request.files.getlist('files[]') if f and f.filename]
        if not files:
            flash('No files selected', 'error')
            return redirect(url_for('upload'))
        
        # One message per file, so the user can see exactly what happened to each
        for file in files:
            if not allowed_file(file.filename):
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
                if not documents:
                    os.remove(filepath)
                    flash(f'No text found in {filename} (it is empty, or a scanned PDF without a text layer)', 'warning')
                    continue
                
                # Add to ChromaDB and rebuild BM25, so both searches find the new chunks
                chunks = ingestor.chunk_documents(documents)
                added = retriever.add_documents(chunks)
            except Exception as e:
                # Don't leave a file on disk that isn't searchable
                app.logger.exception(f"Upload of {filename} failed")
                if os.path.exists(filepath):
                    os.remove(filepath)
                flash(f'Could not add {filename}: {e}', 'error')
                continue
            
            if added:
                flash(f'Added {filename} ({added} new chunk{"s" if added != 1 else ""})', 'success')
            else:
                flash(f'{filename} is already in the index, nothing new was added', 'info')
        
        # On to the question page; the per-file messages are shown there too
        return redirect(url_for('index'))
    
    return render_template('upload.html', uploads=[] if DEMO_MODE else list_uploads())

@app.route('/uploads/<stored_name>/delete', methods=['POST'])
def delete_upload(stored_name):
    """Remove an uploaded document: its chunks from the index, then the file"""
    if DEMO_MODE:
        flash('Uploads are turned off in the online demo', 'warning')
        return redirect(url_for('upload'))
    
    # Only names of files that really are in the uploads folder (no paths like ../)
    if stored_name not in os.listdir(app.config['UPLOAD_FOLDER']):
        flash('That document was not found', 'error')
        return redirect(url_for('upload'))
    
    name = ingestor.upload_display_name(stored_name)
    removed = retriever.remove_uploaded_file(stored_name)
    os.remove(os.path.join(app.config['UPLOAD_FOLDER'], stored_name))
    flash(f'Removed {name} ({removed} chunk{"s" if removed != 1 else ""} taken out of the index)', 'success')
    return redirect(url_for('upload'))

@app.route('/query', methods=['POST'])
def query():
    """Receive the question, then redirect to the results page (Post/Redirect/Get).
    Refreshing a page made by a POST makes the browser ask "Resubmit the form?";
    refreshing the results page (a GET) doesn't. The question is kept in the session
    cookie, not in the address, so it doesn't end up in the browser history."""
    question = request.form.get('question', '').strip()[:MAX_QUESTION_LENGTH]
    if not question:
        flash('Please enter a question', 'error')
        return redirect(url_for('index'))
    session['last_query'] = {'question': question, 'k': parse_k(request.form.get('k'))}
    return redirect(url_for('results'))


@app.route('/results', methods=['GET'])
def results():
    last = session.get('last_query')
    if not last:                    # opened directly, or the session expired
        return redirect(url_for('index'))
    question, k = last['question'], parse_k(str(last['k']))
    
    # Retrieve passages, then generate a cited answer from them
    result = answer_question(retriever, generator, question, k=k)
    
    # Format passages for display
    formatted_results = []
    for s in result['sources']:
        # 0 to 1: the reranker's relevance, or (reranker off) the match score: above 0.5
        # only when both keyword and meaning search found the passage
        score = s['score']
        high, medium = (0.7, 0.3) if retriever.use_reranker else (0.5, 0.4)
        if score > high:
            score_class = "score-high"
        elif score > medium:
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
                         guarded=result.get('guarded'),
                         model=result['model'],
                         results=formatted_results,
                         result_count=len(formatted_results),
                         score_help=("Relevance from the reranker (0-1)" if retriever.use_reranker else
                                     "Match score (0-1): how highly keyword search and meaning search both "
                                     "ranked this passage. Above 0.5 means both searches found it."))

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