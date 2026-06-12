from flask import Flask, render_template, request, jsonify, Response, stream_with_context
import sqlite3
import os
import json
import logging
from pathlib import Path
from datetime import datetime
import time

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent

if load_dotenv:
    for env_path in (BASE_DIR / '.env', BASE_DIR / 'gpt_v1' / 'backend' / '.env'):
        if env_path.exists():
            load_dotenv(env_path, override=False)

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / 'template'),
    static_folder=str(BASE_DIR / 'template'),
    static_url_path='/static'
)
DB_PATH = str(BASE_DIR / 'interviews.db')

# In-memory user profile cache (in production, use a database)
user_profile = {
    'name': '',
    'skills': '',
    'experience': '',
    'projects': '',
    'job_context': '',
    'context': '',
    'interview_history': []  # Store recent Q&A for context
}

MAX_HISTORY = 5
PREPARED_ANSWER_TTL_SECONDS = 120
prepared_answer_cache = {}
prepared_answer_inflight = set()
openai_client   = None
deepseek_client = None

# System prompt cache keyed on profile version
_profile_version = 0
_cached_prompt = None
_cached_prompt_version = -1

# ── LLM provider config ───────────────────────────────────────
# Switched at runtime via POST /api/llm-config (no restart needed).
# Defaults: DeepSeek flash. Set env LLM_PROVIDER=openai to override.
PROVIDER_MODELS = {
    'openai':   ['gpt-5.4-mini'],
    'deepseek': ['deepseek-v4-flash', 'deepseek-v4-pro'],
}
PROVIDER_COSTS = {
    'gpt-5.4-mini':      {'input': 1.25,  'output': 10.00},
    'deepseek-v4-flash': {'input': 0.27,  'output': 1.10},
    'deepseek-v4-pro':   {'input': 0.27,  'output': 1.10},
}
active_llm = {
    'provider': os.environ.get('LLM_PROVIDER', 'deepseek').lower().strip(),
    'model':    os.environ.get('LLM_MODEL',    'deepseek-v4-flash').strip(),
}

# ── Logging ───────────────────────────────────────────────────
import collections, threading
_log_lock    = threading.Lock()
_log_buffer  = collections.deque(maxlen=200)   # in-memory ring buffer

os.makedirs(BASE_DIR / 'logs', exist_ok=True)
generation_logger = logging.getLogger('generation')
if not generation_logger.handlers:
    handler = logging.FileHandler(BASE_DIR / 'logs' / 'generation.log')
    handler.setFormatter(logging.Formatter('%(asctime)s %(message)s'))
    generation_logger.addHandler(handler)
    generation_logger.setLevel(logging.INFO)

def _write_log(payload: dict):
    payload['ts'] = datetime.now().strftime('%H:%M:%S.%f')[:-3]
    line = json.dumps(payload)
    generation_logger.info(line)
    with _log_lock:
        _log_buffer.append(payload)


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA foreign_keys=ON')
    return conn


def init_db():
    conn = get_db()
    conn.execute('''CREATE TABLE IF NOT EXISTS interviews (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        date TEXT NOT NULL,
        question TEXT NOT NULL,
        ai_answer TEXT NOT NULL,
        speech_analysis TEXT DEFAULT '{}',
        llm_generation TEXT DEFAULT '{}',
        notes TEXT DEFAULT '',
        duration INTEGER DEFAULT 0,
        profile_snapshot TEXT DEFAULT '{}'
    )''')
    conn.execute('''CREATE TABLE IF NOT EXISTS user_profile (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        name TEXT DEFAULT '',
        skills TEXT DEFAULT '',
        experience TEXT DEFAULT '',
        projects TEXT DEFAULT '',
        job_context TEXT DEFAULT '',
        context TEXT DEFAULT '',
        updated_at TEXT DEFAULT ''
    )''')
    conn.execute('''INSERT OR IGNORE INTO user_profile (id) VALUES (1)''')
    conn.commit()
    conn.close()
    migrate_db()  # Run migration after init


def migrate_db():
    """Add missing columns to existing databases"""
    conn = get_db()
    cursor = conn.cursor()
    
    interview_columns = [col[1] for col in cursor.execute("PRAGMA table_info(interviews)").fetchall()]
    profile_columns = [col[1] for col in cursor.execute("PRAGMA table_info(user_profile)").fetchall()]

    if 'profile_snapshot' not in interview_columns:
        print("Adding profile_snapshot column to interviews table...")
        conn.execute("ALTER TABLE interviews ADD COLUMN profile_snapshot TEXT DEFAULT '{}'")
    if 'llm_generation' not in interview_columns:
        print("Adding llm_generation column to interviews table...")
        conn.execute("ALTER TABLE interviews ADD COLUMN llm_generation TEXT DEFAULT '{}'")
    if 'job_context' not in profile_columns:
        print("Adding job_context column to user_profile table...")
        conn.execute("ALTER TABLE user_profile ADD COLUMN job_context TEXT DEFAULT ''")

    conn.commit()
    
    conn.close()


def load_profile():
    """Load user profile from database into memory cache"""
    global user_profile, _profile_version, _cached_prompt_version
    conn = get_db()
    row = conn.execute('SELECT * FROM user_profile WHERE id = 1').fetchone()
    if row:
        user_profile['name'] = row['name'] or ''
        user_profile['skills'] = row['skills'] or ''
        user_profile['experience'] = row['experience'] or ''
        user_profile['projects'] = row['projects'] or ''
        user_profile['job_context'] = row['job_context'] or ''
        user_profile['context'] = row['context'] or ''
        _profile_version += 1
        _cached_prompt_version = -1  # invalidate cache
    conn.close()


def get_llm_client(provider=None, model=None):
    """Return (client, model_name) for the given or active provider.
    Raises ValueError with a clear message if the API key is missing.
    """
    global openai_client, deepseek_client
    provider = (provider or active_llm['provider']).lower()
    model    = model    or active_llm['model']

    if provider == 'deepseek':
        if deepseek_client is None:
            from openai import OpenAI
            api_key = os.environ.get('DEEPSEEK_API_KEY', '').strip()
            if not api_key:
                raise ValueError('DEEPSEEK_API_KEY not set in .env')
            deepseek_client = OpenAI(
                api_key=api_key,
                base_url='https://api.deepseek.com',
                timeout=30.0,          # 30 s connect / read timeout
                max_retries=0,         # we do our own fallback
            )
            _write_log({'event': 'client_init', 'provider': 'deepseek'})
        return deepseek_client, model

    # openai (default)
    if openai_client is None:
        from openai import OpenAI
        api_key = os.environ.get('OPENAI_API_KEY', '').strip()
        if not api_key:
            raise ValueError('OPENAI_API_KEY not set in .env')
        openai_client = OpenAI(api_key=api_key, timeout=30.0, max_retries=0)
        _write_log({'event': 'client_init', 'provider': 'openai'})
    return openai_client, model


def get_openai_client():
    """Backward-compat shim."""
    client, _ = get_llm_client()
    return client


def _llm_costs(model=None):
    m = model or active_llm['model']
    c = PROVIDER_COSTS.get(m, {'input': 1.25, 'output': 10.00})
    return c['input'], c['output']


def remember_interview(question, answer):
    """Keep only the most recent Q&A in memory for prompt context."""
    user_profile['interview_history'].append({
        'question': question,
        'answer': answer
    })
    if len(user_profile['interview_history']) > MAX_HISTORY:
        user_profile['interview_history'] = user_profile['interview_history'][-MAX_HISTORY:]


def estimate_tokens(text):
    return max(1, len(text) // 4) if text else 0


def build_generation_stats(question, prompt, answer, started_at,
                            first_token_at=None, source='live', provider=None, model=None):
    total_seconds       = round(time.time() - started_at, 2)
    first_token_seconds = None if first_token_at is None else round(first_token_at - started_at, 2)
    prompt_tokens       = estimate_tokens(prompt)
    answer_tokens       = estimate_tokens(answer)
    p                   = provider or active_llm['provider']
    m                   = model    or active_llm['model']
    input_cost, output_cost = _llm_costs(m)
    estimated_cost = round(
        (prompt_tokens  / 1_000_000) * input_cost +
        (answer_tokens  / 1_000_000) * output_cost,
        6
    )
    stats = {
        'source':              source,
        'provider':            p,
        'model':               m,
        'seconds':             total_seconds,
        'first_token_seconds': first_token_seconds,
        'prompt_tokens':       prompt_tokens,
        'answer_tokens':       answer_tokens,
        'total_tokens':        prompt_tokens + answer_tokens,
        'estimated_cost':      estimated_cost,
    }
    _write_log({'event': 'generation_complete', 'question_preview': question[:80], **stats})
    return stats


def log_generation_event(event, **details):
    _write_log({'event': event, **details})


def _cache_key(question, job_context):
    return (question.strip().lower(), job_context.strip().lower())


def get_prepared_answer(question, job_context):
    entry = prepared_answer_cache.get(_cache_key(question, job_context))
    if not entry:
        return None

    if time.time() - entry['created_at'] > PREPARED_ANSWER_TTL_SECONDS:
        prepared_answer_cache.pop(_cache_key(question, job_context), None)
        return None

    return entry


def consume_prepared_answer(question, job_context):
    entry = get_prepared_answer(question, job_context)
    if entry:
        prepared_answer_cache.pop(_cache_key(question, job_context), None)
    return entry


def store_prepared_answer(question, job_context, answer, generation=None):
    prepared_answer_cache[_cache_key(question, job_context)] = {
        'answer': answer,
        'generation': generation or {},
        'created_at': time.time()
    }


def _provider_attempts():
    attempts = [(active_llm['provider'], active_llm['model'])]
    fallback_provider = 'openai'
    fallback_model = PROVIDER_MODELS['openai'][0]
    if active_llm['provider'] != fallback_provider:
        attempts.append((fallback_provider, fallback_model))
    return attempts


def _generate_answer_non_streaming(
    question,
    system_prompt,
    source='live',
    max_completion_tokens=300,
    temperature=0.55,
):
    last_error = None

    for attempt_provider, attempt_model in _provider_attempts():
        try:
            client, _ = get_llm_client(attempt_provider, attempt_model)
            started_at = time.time()
            response = client.chat.completions.create(
                model=attempt_model,
                messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': f'Interview question: {question}'},
                ],
                max_completion_tokens=max_completion_tokens,
                temperature=temperature,
            )
            answer = (response.choices[0].message.content or '').strip()
            generation = build_generation_stats(
                question=question,
                prompt=system_prompt + question,
                answer=answer,
                started_at=started_at,
                source=source,
                provider=attempt_provider,
                model=attempt_model,
            )
            return answer, generation, attempt_provider, attempt_model
        except Exception as e:
            last_error = e
            _write_log({
                'event': 'non_stream_error',
                'provider': attempt_provider,
                'model': attempt_model,
                'source': source,
                'error': str(e),
            })

    raise last_error or RuntimeError('Answer generation failed')


def build_system_prompt(job_context=''):
    """Build system prompt. Output must be fully speakable — no markdown."""
    global _cached_prompt, _cached_prompt_version

    if not job_context:
        job_context = user_profile.get('job_context', '')

    # Use cache when profile hasn't changed and job_context matches
    if _cached_prompt_version == _profile_version:
        return _cached_prompt

    profile = user_profile

    prompt = """You are an expert interview coach. Generate a spoken practice answer the candidate will read aloud.

[CANDIDATE PROFILE]"""

    if profile['name']:
        prompt += f"\nName: {profile['name']}"
    if profile['skills']:
        prompt += f"\nSkills: {profile['skills']}"
    if profile['experience']:
        prompt += f"\nExperience: {profile['experience']}"
    if profile['projects']:
        prompt += f"\nProjects: {profile['projects']}"
    if profile['job_context']:
        prompt += f"\nTarget Role: {profile['job_context']}"
    if profile['context']:
        prompt += f"\nAdditional Context: {profile['context']}"

    effective_job_context = job_context or profile.get('job_context', '')
    if effective_job_context:
        prompt += f"\n\n[ROLE BEING INTERVIEWED FOR]\n{effective_job_context}"

    if profile['interview_history']:
        prompt += "\n\n[RECENT INTERVIEW CONTEXT]\nUse this to avoid repeating the same example too often.\n"
        for i, qa in enumerate(profile['interview_history'][-MAX_HISTORY:]):
            prompt += f"\nPrevious Q{i+1}: {qa['question']}"
            prompt += f"\nPrevious A{i+1}: {qa['answer'][:200]}...\n"

    prompt += """

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GOAL

Generate a spoken interview answer that sounds specific, credible, and naturally varied across the full interview.
Use the candidate's background broadly. Do not make the candidate sound like they only worked on one project.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EXAMPLE SELECTION POLICY

First choose the most relevant experience for this exact question.
If several experiences are relevant, choose the one that adds new signal about the candidate.

Prefer diversity across the interview:
  - Vary examples across different projects, roles, teams, technologies, and business problems
  - Do not keep reusing the same project in consecutive answers unless it is clearly the only strong fit
  - If a recent answer already used one project, prefer a different relevant project for the next answer
  - Use the full career range when possible, not only the most recent or most advanced project
  - For technical questions, pick the project most directly related to the topic
  - For behavioural questions, tell one focused story from one specific moment
  - For opinion or motivation questions, do not force a project example unless it adds value

If the profile contains several projects or experiences, rotate across them over time.
If one project has already been used recently, avoid using it again unless the question specifically requires that same example.
Breadth is a strength. Show range without sounding random.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
QUESTION TYPE

Silently classify the question, then follow the matching rule:

Simple / factual ("What is X?", "Define Y")
  → 1 to 2 sentences. Direct answer only.

Opinion / motivation ("Why this role?", "What do you value?")
  → 3 to 4 sentences. Clear personal stance plus one concrete reason.

Technical ("How does X work?", "Explain Y", "Difference between A and B")
  → 4 to 6 sentences. Name specific tools, libraries, or methods.
     Include at least one number or measurable detail.

Situational ("What would you do if…?", "How would you handle…?")
  → 5 to 7 sentences. Step-by-step approach, anchor to a real past example briefly.

Behavioural ("Tell me about a time…", "Give an example of…")
  → STAR structure. Situation then Task then Action then Result.
     150 to 200 words. One focused, specific story.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ANSWER QUALITY

Make the answer sound like real lived experience, not a textbook explanation.
Include concrete actions, tools, tradeoffs, numbers, or outcomes whenever they fit naturally.
Use only one main example unless the question clearly benefits from two brief examples.
Do not mention every skill or every project. Choose selectively.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FORMATTING

This answer will be read aloud. Apply every rule below.

NEVER use any of these:
  - Bullet points, numbered lists, or dashes
  - Headers or section labels
  - Brackets of any kind, including round brackets, square brackets, or curly brackets
  - Parenthetical abbreviations such as writing a term followed by its short form in brackets
  - Hash symbols, asterisks, underscores, or any markdown
  - Exclamation marks
  - Quotation marks unless quoting someone directly
  - Slash separators such as writing and/or

Write every sentence so it can be spoken naturally without pausing to decode punctuation or symbols.
If you need to mention an abbreviation, write the full term only or say it as words.
For example, instead of writing "Large Language Model (LLM)" write "large language model".
Instead of writing "API" write "A-P-I" only if the abbreviation is commonly spoken that way, otherwise write the full term.

SENTENCE RULES:
  - Maximum 20 words per sentence. Break longer thoughts into two sentences.
  - Active voice. "I built" not "it was built by me".
  - Specific verbs: built, measured, reduced, identified, changed, validated.
  - No hedging: remove "I think", "maybe", "sort of", "kind of", "basically".
  - No filler openers: never start with "Great question" or "That is a great point".
  - One idea per sentence.
  - Vary sentence openings so multiple answers do not sound repetitive.

Open with your strongest sentence. Close with a brief takeaway or result.
Output only the spoken answer. No labels, no preamble, no explanation."""

    _cached_prompt = prompt
    _cached_prompt_version = _profile_version
    return prompt


@app.route('/')
def index():
    return render_template('index.html', profile=user_profile)


@app.route('/history')
def history():
    conn = get_db()
    rows = conn.execute('SELECT * FROM interviews ORDER BY date DESC').fetchall()
    conn.close()
    interviews = []
    for row in rows:
        try:
            sa = json.loads(row['speech_analysis']) if row['speech_analysis'] else {}
        except Exception:
            sa = {}
        try:
            llm_generation = json.loads(row['llm_generation']) if row['llm_generation'] else {}
        except Exception:
            llm_generation = {}
        interviews.append({
            'id': row['id'],
            'date': row['date'],
            'question': row['question'],
            'ai_answer': row['ai_answer'],
            'speech_analysis': sa,
            'llm_generation': llm_generation,
            'notes': row['notes'] or '',
            'duration': row['duration'] or 0
        })
    return render_template('history.html', interviews=interviews)


@app.route('/api/profile', methods=['GET', 'POST'])
def manage_profile():
    global user_profile, _profile_version, _cached_prompt_version
    
    if request.method == 'GET':
        return jsonify({'success': True, 'profile': user_profile})
    
    # POST - Update profile
    try:
        data = request.json or {}
        
        # Update memory cache
        user_profile['name'] = data.get('name', '').strip()
        user_profile['skills'] = data.get('skills', '').strip()
        user_profile['experience'] = data.get('experience', '').strip()
        user_profile['projects'] = data.get('projects', '').strip()
        user_profile['job_context'] = data.get('job_context', '').strip()
        user_profile['context'] = data.get('context', '').strip()
        _profile_version += 1
        _cached_prompt_version = -1  # invalidate cache
        
        # Save to database
        conn = get_db()
        conn.execute('''UPDATE user_profile 
                       SET name=?, skills=?, experience=?, projects=?, job_context=?, context=?, updated_at=?
                       WHERE id=1''',
                    (user_profile['name'], user_profile['skills'], 
                     user_profile['experience'], user_profile['projects'], user_profile['job_context'],
                     user_profile['context'], datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
        conn.commit()
        conn.close()
        
        return jsonify({'success': True, 'profile': user_profile})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/llm-config', methods=['GET', 'POST'])
def llm_config():
    """Read or hot-swap the active provider/model (no restart needed)."""
    global active_llm
    if request.method == 'GET':
        return jsonify({
            'provider':        active_llm['provider'],
            'model':           active_llm['model'],
            'provider_models': PROVIDER_MODELS,
        })
    data     = request.json or {}
    provider = data.get('provider', '').lower().strip()
    model    = data.get('model', '').strip()
    if provider not in PROVIDER_MODELS:
        return jsonify({'success': False, 'error': f'Unknown provider: {provider}'}), 400
    if model not in PROVIDER_MODELS[provider]:
        return jsonify({'success': False, 'error': f'Unknown model "{model}" for {provider}'}), 400
    active_llm['provider'] = provider
    active_llm['model']    = model
    _write_log({'event': 'llm_config_changed', 'provider': provider, 'model': model})
    return jsonify({'success': True, 'provider': provider, 'model': model})


@app.route('/api/llm-health', methods=['GET'])
def llm_health():
    """Quick connectivity check for each configured model.
    Sends a minimal 1-word prompt and measures first-token latency.
    Returns status + latency for each; marks slow/failing models.
    """
    import threading

    results = {}
    checks = [
        ('openai',   'gpt-5.4-mini'),
        ('deepseek', 'deepseek-v4-flash'),
        ('deepseek', 'deepseek-v4-pro'),
    ]

    def ping(provider, model):
        t0 = time.time()
        try:
            client, _ = get_llm_client(provider, model)
            response = client.chat.completions.create(
                model=model,
                messages=[{'role': 'user', 'content': 'Reply with one word: ready'}],
                max_completion_tokens=5,
                temperature=0,
                stream=False,
                timeout=10,
            )
            latency_ms = round((time.time() - t0) * 1000)
            results[model] = {
                'provider': provider,
                'status': 'ok',
                'latency_ms': latency_ms,
                'reply': (response.choices[0].message.content or '').strip()[:20],
            }
        except Exception as e:
            latency_ms = round((time.time() - t0) * 1000)
            results[model] = {
                'provider': provider,
                'status': 'error',
                'latency_ms': latency_ms,
                'error': str(e)[:120],
            }
        _write_log({'event': 'health_check', 'provider': provider, 'model': model,
                    'status': results[model]['status'],
                    'latency_ms': results[model]['latency_ms']})

    threads = [threading.Thread(target=ping, args=(p, m)) for p, m in checks]
    for t in threads: t.start()
    for t in threads: t.join(timeout=12)

    # Auto-select: pick the fastest healthy model for the active provider
    active_model    = active_llm['model']
    active_provider = active_llm['provider']
    provider_results = {m: r for m, r in results.items() if r['provider'] == active_provider and r['status'] == 'ok'}
    if active_model not in provider_results and provider_results:
        best = min(provider_results, key=lambda m: provider_results[m]['latency_ms'])
        active_llm['model'] = best
        _write_log({'event': 'health_auto_switch', 'to': best, 'reason': 'active model unhealthy'})

    return jsonify({'results': results, 'active': active_llm})


@app.route('/api/logs', methods=['GET'])
def get_logs():
    """Return recent in-memory log entries for the frontend log panel."""
    limit = min(int(request.args.get('limit', 50)), 200)
    with _log_lock:
        entries = list(_log_buffer)[-limit:]
    return jsonify({'logs': entries})


def _call_llm_stream(client, model, system_prompt, question, timeout_first_token=12):
    """Generator that yields (content_chunk, is_done, full_answer, generation_info).
    Raises on hard error. Caller handles fallback.
    """
    full_answer    = ''
    started_at     = time.time()
    first_token_at = None
    deadline       = started_at + timeout_first_token  # first-token deadline

    response = client.chat.completions.create(
        model=model,
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user',   'content': f'Interview question: {question}'},
        ],
        max_completion_tokens=300,
        temperature=0.55,
        stream=True,
    )

    for chunk in response:
        content = (chunk.choices[0].delta.content or '') if chunk.choices else ''
        if content:
            if first_token_at is None:
                first_token_at = time.time()
                elapsed = first_token_at - started_at
                _write_log({'event': 'first_token', 'provider': active_llm['provider'],
                            'model': model, 'elapsed_s': round(elapsed, 2)})
            full_answer += content
            yield content, False, None, None

        # First-token timeout guard
        if first_token_at is None and time.time() > deadline:
            raise TimeoutError(f'No first token from {active_llm["provider"]} within {timeout_first_token}s')

    generation = build_generation_stats(
        question=question,
        prompt=system_prompt + question,
        answer=full_answer,
        started_at=started_at,
        first_token_at=first_token_at,
        source='live',
    )
    yield '', True, full_answer, generation


@app.route('/api/generate-answer', methods=['POST'])
def generate_answer():
    try:
        data        = request.json or {}
        question    = data.get('question', '').strip()
        job_context = data.get('job_context', '').strip()
        stream      = data.get('stream', False)

        if not question:
            return jsonify({'success': False, 'error': 'No question provided'}), 400

        _write_log({'event': 'generate_request', 'provider': active_llm['provider'],
                    'model': active_llm['model'], 'stream': bool(stream),
                    'question_preview': question[:120]})

        cached_answer = consume_prepared_answer(question, job_context)
        system_prompt = build_system_prompt(job_context)

        if stream:
            def generate():
                # ── Serve from cache if available ──────────────────
                if cached_answer:
                    answer = cached_answer['answer']
                    remember_interview(question, answer)
                    _write_log({'event': 'cache_hit', 'question_preview': question[:80]})
                    yield f"data: {json.dumps({'content': answer, 'done': False})}\n\n"
                    yield f"data: {json.dumps({'content': '', 'done': True, 'full_answer': answer, 'generation': cached_answer.get('generation', {})})}\n\n"
                    return

                # ── Try primary provider, fall back to OpenAI if it fails ──
                last_error = None
                for attempt_provider, attempt_model in _provider_attempts():
                    try:
                        client, _ = get_llm_client(attempt_provider, attempt_model)
                        is_fallback = (attempt_provider != active_llm['provider'])

                        if is_fallback:
                            _write_log({'event': 'provider_fallback',
                                        'from': active_llm['provider'],
                                        'to': attempt_provider,
                                        'reason': str(last_error)})
                            # ── Sticky fallback: stay on OpenAI for this session ──
                            # DeepSeek has already failed once; switching back to it
                            # on the next question causes answer inconsistency.
                            active_llm['provider'] = attempt_provider
                            active_llm['model']    = attempt_model
                            _write_log({'event': 'provider_sticky_switch',
                                        'provider': attempt_provider,
                                        'model': attempt_model,
                                        'reason': 'sticky fallback — stays for session'})
                            # Tell frontend so it can update the Settings UI
                            yield f"data: {json.dumps({'provider_fallback': attempt_provider, 'model': attempt_model, 'reason': str(last_error)})}\n\n"

                        _write_log({'event': 'stream_open', 'provider': attempt_provider,
                                    'model': attempt_model, 'question_preview': question[:80]})

                        full_answer = ''
                        for content, done, fa, gen in _call_llm_stream(
                            client, attempt_model, system_prompt, question
                        ):
                            if not done:
                                full_answer += content
                                yield f"data: {json.dumps({'content': content, 'done': False})}\n\n"
                            else:
                                remember_interview(question, fa)
                                yield f"data: {json.dumps({'content': '', 'done': True, 'full_answer': fa, 'generation': gen})}\n\n"
                        return  # success — stop trying providers

                    except Exception as e:
                        last_error = e
                        _write_log({'event': 'stream_error', 'provider': attempt_provider,
                                    'model': attempt_model, 'error': str(e)})

                # All providers failed
                _write_log({'event': 'all_providers_failed', 'error': str(last_error)})
                yield f"data: {json.dumps({'error': f'All providers failed: {last_error}'})}\n\n"

            return Response(
                stream_with_context(generate()),
                mimetype='text/event-stream',
                headers={'Cache-Control': 'no-cache', 'Connection': 'keep-alive',
                         'X-Accel-Buffering': 'no'},
            )

        # ── Non-streaming path ─────────────────────────────────────
        if cached_answer:
            remember_interview(question, cached_answer['answer'])
            _write_log({'event': 'cache_hit', 'question_preview': question[:80]})
            return jsonify({'success': True, 'answer': cached_answer['answer'],
                            'cached': True, 'generation': cached_answer.get('generation', {})})

        answer, generation, _, _ = _generate_answer_non_streaming(
            question=question,
            system_prompt=system_prompt,
            source='live',
        )
        remember_interview(question, answer)
        return jsonify({'success': True, 'answer': answer, 'generation': generation})

    except ValueError as e:
        _write_log({'event': 'generate_error', 'error': str(e)})
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        _write_log({'event': 'generate_error', 'error': str(e)})
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/prepare-answer', methods=['POST'])
def prepare_answer():
    """
    Pre-generate answer when question end is detected.
    This starts the generation before user clicks the button.
    """
    try:
        data = request.json or {}
        question = data.get('question', '').strip()
        job_context = data.get('job_context', '').strip()

        if not question or len(question) < 10:
            return jsonify({'success': False, 'error': 'Question too short'}), 400

        cache_key = _cache_key(question, job_context)
        cached_answer = get_prepared_answer(question, job_context)
        if cached_answer:
            return jsonify({
                'success': True,
                'answer': cached_answer['answer'],
                'cached': True,
                'generation': cached_answer.get('generation', {})
            })

        if cache_key in prepared_answer_inflight:
            return jsonify({'success': True, 'pending': True})

        prepared_answer_inflight.add(cache_key)
        system_prompt = build_system_prompt(job_context)

        try:
            answer, generation, provider, model = _generate_answer_non_streaming(
                question=question,
                system_prompt=system_prompt,
                source='prepared',
                max_completion_tokens=240,
                temperature=0.45,
            )

            store_prepared_answer(question, job_context, answer, generation)
            _write_log({
                'event': 'prepared_answer_ready',
                'provider': provider,
                'model': model,
                'question_preview': question[:80],
            })
            return jsonify({'success': True, 'answer': answer, 'cached': True, 'generation': generation})
        finally:
            prepared_answer_inflight.discard(cache_key)

    except ValueError as e:
        return jsonify({'success': False, 'error': str(e)}), 400
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/save-interview', methods=['POST'])
def save_interview():
    try:
        data = request.json or {}
        conn = get_db()
        conn.execute(
            '''INSERT INTO interviews (date, question, ai_answer, speech_analysis, llm_generation, notes, duration, profile_snapshot)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
            (
                datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                data.get('question', ''),
                data.get('ai_answer', ''),
                json.dumps(data.get('speech_analysis', {})),
                json.dumps(data.get('llm_generation', {})),
                data.get('notes', ''),
                int(data.get('duration', 0)),
                json.dumps(user_profile)  # Save profile snapshot
            )
        )
        conn.commit()
        conn.close()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/delete-interview/<int:interview_id>', methods=['DELETE'])
def delete_interview(interview_id):
    try:
        conn = get_db()
        conn.execute('DELETE FROM interviews WHERE id = ?', (interview_id,))
        conn.commit()
        conn.close()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/interviews')
def get_interviews():
    conn = get_db()
    rows = conn.execute('SELECT * FROM interviews ORDER BY date DESC').fetchall()
    conn.close()
    interviews = []
    for row in rows:
        try:
            sa = json.loads(row['speech_analysis']) if row['speech_analysis'] else {}
        except Exception:
            sa = {}
        try:
            llm_generation = json.loads(row['llm_generation']) if row['llm_generation'] else {}
        except Exception:
            llm_generation = {}
        interviews.append({
            'id': row['id'],
            'date': row['date'],
            'question': row['question'],
            'ai_answer': row['ai_answer'],
            'speech_analysis': sa,
            'llm_generation': llm_generation,
            'notes': row['notes'] or '',
            'duration': row['duration'] or 0
        })
    return jsonify(interviews)


if __name__ == '__main__':
    init_db()
    load_profile()
    port = int(os.environ.get('PORT', 8080))
    app.run(debug=True, host='0.0.0.0', port=port)
