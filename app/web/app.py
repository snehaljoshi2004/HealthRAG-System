# app.py
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session
from app import settings
from app.retrieval.retriever import HybridRetriever, IndexNotReady
from app.ingestion.ingestion import HealthcareDocumentIngestor
from app.generation.generator import AnswerGenerator, answer_question
from app.paths import RESULTS_DIR, UPLOADS_DIR
from datetime import datetime
import hashlib
import json
import os
import re
import secrets
import threading

# Templates and static files sit next to this file, in app/web/templates and app/web/static
app = Flask(__name__)
# Secret key signs the session cookie. Set FLASK_SECRET_KEY in .env to keep sessions
# across restarts; otherwise a random key is generated each time the app starts.
app.secret_key = settings.text('FLASK_SECRET_KEY') or secrets.token_hex(32)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
# Demo mode (DEMO_MODE=1, for the public online demo): uploads are turned off, because
# on a shared server every visitor's uploads would land in the same index that
# everyone searches, and strangers could fill the disk or the LLM quota.
DEMO_MODE = settings.flag('DEMO_MODE')

@app.context_processor
def inject_demo_mode():
    """Make demo_mode available in every template"""
    return {'demo_mode': DEMO_MODE}

# Uploaded files are kept here, so re-running ingestion includes them (ignored by Git)
app.config['UPLOAD_FOLDER'] = str(UPLOADS_DIR)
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
    except (TypeError, ValueError, OverflowError):
        return default
    return max(1, min(k, MAX_K))

def clean_question(value):
    """The question as text, at most MAX_QUESTION_LENGTH characters; '' if it isn't text.
    Broken characters (half of an emoji) are dropped: the tokenizer can't read them."""
    if not isinstance(value, str):
        return ''
    return value.encode('utf-8', 'ignore').decode('utf-8').strip()[:MAX_QUESTION_LENGTH]

def safe_filename(filename):
    """The file name without folders or characters Windows forbids, and not too long to store.
    Letters of every language are kept (werkzeug's secure_filename drops them, which turned
    a Hindi name like "रिपोर्ट.pdf" into "pdf", a file without a type)."""
    stem, extension = re.split(r'[\\/]', filename)[-1].rsplit('.', 1)
    stem = re.sub(r'[\x00-\x1f<>:"|?*]', '_', stem)
    stem = stem.encode('utf-8', 'ignore')[:120].decode('utf-8', 'ignore').strip(' .')
    return f"{stem or 'document'}.{extension.lower()}"

def index_file(stored_name):
    """Add one stored upload to the search index. Returns how many chunks were new,
    or None if the file has no text."""
    documents = ingestor.load_file(os.path.join(app.config['UPLOAD_FOLDER'], stored_name),
                                   display_name=ingestor.upload_display_name(stored_name), uploaded=True)
    if not documents:
        return None
    # Goes to ChromaDB and rebuilds BM25, so both searches find the new chunks
    return retriever.add_documents(ingestor.chunk_documents(documents))

def stored_uploads():
    """Names of the uploaded files. The folder is made again if someone deleted it."""
    folder = app.config['UPLOAD_FOLDER']
    os.makedirs(folder, exist_ok=True)
    return sorted(name for name in os.listdir(folder) if os.path.isfile(os.path.join(folder, name)))

# One upload or removal at a time. A double click sends the same file twice at once; the second
# one then found "nothing new" and deleted the file the first one had just added.
uploads_lock = threading.Lock()

@app.before_request
def refuse_other_websites():
    """A page on another website could send a form to this app (an upload, a removal) behind your
    back. Browsers say where a request comes from; tools like curl send nothing and still work."""
    if request.method == 'POST' and request.headers.get('Sec-Fetch-Site') == 'cross-site':
        return jsonify({'error': 'Requests from other websites are not allowed'}), 403

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

@app.route('/')
def index():
    # Documents uploaded through the app (kept in app/data/uploads)
    uploaded_count = 0 if DEMO_MODE else len(list_uploads())
    return render_template('index.html', uploaded_count=uploaded_count)

def add_upload(file):
    """Store and index one uploaded file, and flash a message about what happened to it"""
    if not allowed_file(file.filename):
        flash(f'Skipped {file.filename}: only PDF, Markdown, TXT and HTML files are supported', 'warning')
        return
    
    filename = safe_filename(file.filename)
    content = file.read()
    # Stored files are named after their content, so the same content is kept once,
    # whatever it is called
    content_id = hashlib.sha256(content).hexdigest()[:12]
    counts = retriever.uploaded_chunk_counts()
    same = [name for name in [*counts, *stored_uploads()] if name.startswith(content_id + '_')]
    if same and counts.get(same[0]):
        if same[0] not in stored_uploads():     # it was deleted by hand: put it back
            with open(os.path.join(app.config['UPLOAD_FOLDER'], same[0]), 'wb') as f:
                f.write(content)
        flash(f'{filename} is already uploaded (as {ingestor.upload_display_name(same[0])}), '
              'nothing new was added', 'info')
        return
    
    stored_name = same[0] if same else f"{content_id}_{filename}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], stored_name)
    try:
        with open(filepath, 'wb') as f:
            f.write(content)
        added = index_file(stored_name)
    except Exception as e:
        app.logger.exception(f"Upload of {filename} failed")
        flash(f'Could not add {filename}: {e}', 'error')
        retriever.remove_uploaded_file(stored_name)     # if it was partly added
        added = 0
    else:
        if added:
            flash(f'Added {filename} ({added} new chunk{"s" if added != 1 else ""})', 'success')
        elif added is None:
            flash(f'No text found in {filename} (it is empty, or a scanned PDF without a text layer)', 'warning')
        else:
            flash(f'Everything in {filename} is already in the index, nothing new was added', 'info')
    if not added and os.path.exists(filepath):
        os.remove(filepath)     # don't keep a file that isn't searchable

def list_uploads():
    """Uploaded documents on this machine, newest first, with their chunk counts. A file that was
    deleted by hand but is still in the search index is listed too, so that it can be removed."""
    folder = app.config['UPLOAD_FOLDER']
    chunk_counts = retriever.uploaded_chunk_counts()
    uploads = []
    files = stored_uploads()
    for stored_name in files + [name for name in chunk_counts if name not in files]:
        path = os.path.join(folder, stored_name)
        exists = stored_name in files
        modified = os.path.getmtime(path) if exists else 0
        uploads.append({
            'stored_name': stored_name,
            'name': ingestor.upload_display_name(stored_name),
            'type': os.path.splitext(stored_name)[1].lstrip('.').upper(),
            'size_kb': os.path.getsize(path) / 1024 if exists else 0,
            'modified': modified,
            'uploaded': datetime.fromtimestamp(modified).strftime('%d %b %Y, %H:%M') if exists else 'file deleted, still searched',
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
        with uploads_lock:
            for file in files:
                add_upload(file)
        
        # On to the question page; the per-file messages are shown there too
        return redirect(url_for('index'))
    
    return render_template('upload.html', uploads=[] if DEMO_MODE else list_uploads())

@app.route('/uploads/<stored_name>/delete', methods=['POST'])
def delete_upload(stored_name):
    """Remove an uploaded document: its chunks from the index, then the file"""
    if DEMO_MODE:
        flash('Uploads are turned off in the online demo', 'warning')
        return redirect(url_for('upload'))
    
    with uploads_lock:
        remove_upload(stored_name)
    return redirect(url_for('upload'))

def remove_upload(stored_name):
    # Only names of real uploads (no paths like ../)
    if stored_name not in [u['stored_name'] for u in list_uploads()]:
        flash('That document was not found', 'error')
        return
    
    name = ingestor.upload_display_name(stored_name)
    try:    # the file first: if Windows has it locked, nothing has been changed yet
        os.remove(os.path.join(app.config['UPLOAD_FOLDER'], stored_name))
    except FileNotFoundError:
        pass                        # already deleted by hand: take it out of the index
    except OSError as e:
        flash(f'Could not remove {name}: {e.strerror}. Is it open in another program?', 'error')
        return
    removed = retriever.remove_uploaded_file(stored_name)
    # A passage that two uploads share is indexed once, under the first one. If that one was
    # just removed, the passage must come back for the other (only missing chunks are added).
    for other in stored_uploads():
        try:
            index_file(other)
        except Exception:
            app.logger.exception(f"Could not check {other} after removing {stored_name}")
    flash(f'Removed {name} ({removed} chunk{"s" if removed != 1 else ""} taken out of the index)', 'success')

@app.route('/query', methods=['POST'])
def query():
    """Receive the question, then redirect to the results page (Post/Redirect/Get).
    Refreshing a page made by a POST makes the browser ask "Resubmit the form?";
    refreshing the results page (a GET) doesn't. The question is kept in the session
    cookie, not in the address, so it doesn't end up in the browser history."""
    question = clean_question(request.form.get('question'))
    if not question:
        flash('Please enter a question', 'error')
        return redirect(url_for('index'))
    session['last_query'] = {'question': question, 'k': parse_k(request.form.get('k')),
                             'uploads': request.form.get('include_uploads') == '1'}
    return redirect(url_for('results'))


@app.route('/results', methods=['GET'])
def results():
    last = session.get('last_query')
    if not last:                    # opened directly, or the session expired
        return redirect(url_for('index'))
    question, k = last['question'], parse_k(str(last['k']))
    
    # Retrieve passages, then generate a cited answer from them
    result = answer_question(retriever, generator, question, k=k, include_uploads=last.get('uploads', True))
    
    # Format passages for display
    formatted_results = []
    for s in result['sources']:
        # 0 to 1: the reranker's relevance, or (reranker off) the match score: above 0.5
        # only when both keyword and meaning search found the passage
        score = s['score']
        high, medium = (0.7, 0.3) if retriever.use_reranker else (0.5, 0.25)      # 0.25: 3rd in one search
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
            'own_report': s.get('own_report', False),
        })
    
    return render_template('results.html', 
                         question=question, 
                         answer=result['answer'],
                         answer_error=result['error'],
                         guarded=result.get('guarded'),
                         check=result.get('check'),
                         model=result['model'],
                         results=formatted_results,
                         result_count=len(formatted_results),
                         used=result['used'],
                         score_help=("Relevance from the reranker (0-1)" if retriever.use_reranker else
                                     "Match score (0-1): how highly keyword search and meaning search both "
                                     "ranked this passage. Above 0.5 means both searches found it."))

@app.route('/evaluate', methods=['GET'])
def evaluate():
    """Show the latest saved benchmark (run: python -m app.evaluation.benchmark)"""
    summary_path = str(RESULTS_DIR / 'benchmark_summary.json')
    summary = None
    if os.path.exists(summary_path):
        with open(summary_path, encoding='utf-8') as f:
            try:
                summary = json.load(f)
            except ValueError:      # cut off while it was being written: the page says to run it again
                app.logger.exception(f"{summary_path} is damaged")
    return render_template('evaluation.html', summary=summary)

@app.route('/api/query', methods=['POST'])
def api_query():
    """JSON API endpoint: the answer, the passages it cites, and all retrieved passages"""
    data = request.get_json(silent=True)
    data = data if isinstance(data, dict) else {}
    question = clean_question(data.get('question'))
    if not question:
        return jsonify({'error': 'Send JSON with a "question" field'}), 400
    k = parse_k(data.get('k'))
    
    result = answer_question(retriever, generator, question, k=k)
    for s in result['sources']:
        s['content'] = s['content'][:500]  # Limit content length
    return jsonify(result)

@app.errorhandler(IndexNotReady)
def index_not_ready(error):
    """The index is being rebuilt, or was built with another model: say so, not just "error 500" """
    return jsonify({'error': f'{error} If it is being built right now, wait a minute and reload.'}), 503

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
        debug=settings.flag('FLASK_DEBUG'),
        host=settings.text('HOST', '127.0.0.1'),
        port=settings.number('PORT', 5000, minimum=1, maximum=65535),
    )