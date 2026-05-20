/* ══════════════════════════════════════════════════════════
   InterviewAI — Main Application Logic
   ══════════════════════════════════════════════════════════ */

// ── State Machine ────────────────────────────────────────────
const STATE = {
  IDLE:             'idle',
  RECORDING:        'recording',
  QUESTION_READY:   'question_ready',
  GENERATING:       'generating',
  ANSWER_READY:     'answer_ready',
  ANSWERING:        'answering',
  RESULTS:          'results'
};

let currentState = STATE.IDLE;
let currentQuestion = '';
let currentAnswer   = '';
let currentGeneration = null;
let autoAnswerStartTimer = null;
let autoAnswerFinishTimer = null;
let autoGenerateQuestionTimer = null;
let autoNextQuestionTimer = null;
let questionFinalizeTimer = null;
let micWarmupAttempted = false;
let practiceQuestionVisible = false;
let wakeLockSentinel = null;
let practicePlaybackStarted = false;
let generationSessionId = 0;

// ── Speech Recognition ───────────────────────────────────────
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let questionRecog = null;
let answerRecog   = null;
let questionRecognitionActive = false;
let manuallyStopping = false;
let liveTranscript = '';
let interimTranscript = '';

const isAndroid = /Android/i.test(navigator.userAgent);

// ── Auto-Scroll ───────────────────────────────────────────────
let scrollRAF       = null;
let scrollPaused    = false;
let scrollProgress  = 0;
let scrollDurationMs = 0;
let scrollStartTime  = 0;
let scrollStartOffset = 0;
let scrollInterval   = null;  // Fallback interval for Android

// Add these after your existing state variables
let preCachedAnswer = null;  // Store pre-generated answer + generation stats
let prepareAnswerPromise = null;
let preparedAnswerKey = '';
let questionEndTimer = null;  // Timer for detecting question end
let silenceThreshold = isAndroid ? 2000 : 3000;  // overridden by appSettings at runtime
let autoSaveEnabled = true;   // Auto-save after answering
let userProfile = {
  name: '',
  skills: '',
  experience: '',
  projects: '',
  job_context: '',
  context: ''
};

const QUESTION_END_GRACE_MS = isAndroid ? 750 : 500;
const AUTO_NEXT_RESULTS_DELAY_MS = 1200;
const AUTO_NEXT_RECORDING_DELAY_MS = isAndroid ? 220 : 80;

// ── LLM Health Checker ───────────────────────────────────────
// Runs on page load + every 5 minutes. Shows status in Settings modal.
// Pre-identifies slow/failing models before the user starts an interview.
let _llmHealth = {};   // { model: { status, latency_ms, provider } }

async function runLLMHealthCheck() {
  try {
    const res  = await fetch('/api/llm-health');
    const data = await res.json();
    _llmHealth = data.results || {};

    // Sync active_llm with whatever the server auto-selected
    if (data.active) {
      llmConfig.provider = data.active.provider;
      llmConfig.model    = data.active.model;
    }

    _renderHealthStatus();
    console.log('[Health]', _llmHealth);

    // Warn if the active model is unhealthy
    const activeResult = _llmHealth[llmConfig.model];
    if (activeResult?.status === 'error') {
      showToast(`⚠️ ${llmConfig.model} is unavailable. Switched to fallback.`, 'warning', 4000);
    } else if (activeResult?.latency_ms > 5000) {
      showToast(`⚠️ ${llmConfig.model} is slow (${activeResult.latency_ms}ms). Consider switching.`, 'warning', 4000);
    }
  } catch (e) {
    console.warn('[Health] Check failed:', e);
  }
}

function _renderHealthStatus() {
  const container = $('stg-health-status');
  if (!container) return;

  const models = ['gpt-5.4-mini', 'deepseek-v4-flash', 'deepseek-v4-pro'];
  container.innerHTML = models.map(model => {
    const r = _llmHealth[model];
    if (!r) return `<div class="health-row"><span class="health-name">${model}</span><span class="health-badge pending">—</span></div>`;

    const badge   = r.status === 'ok' ? (r.latency_ms < 3000 ? 'good' : 'slow') : 'bad';
    const badgeTxt = r.status === 'ok' ? `${r.latency_ms}ms` : 'Error';
    const active  = llmConfig.model === model ? ' (active)' : '';
    return `<div class="health-row">
      <span class="health-name">${model}${active}</span>
      <span class="health-badge ${badge}">${badgeTxt}</span>
    </div>`;
  }).join('');
}

// ── LLM provider / model (synced with server) ────────────────
const PROVIDER_MODELS = {
  openai:   ['gpt-5.4-mini'],
  deepseek: ['deepseek-v4-flash', 'deepseek-v4-pro'],
};
const PROVIDER_LABELS = {
  'gpt-5.4-mini':      'GPT-5.4 Mini — fast & efficient',
  'deepseek-v4-flash': 'V4 Flash — fast & cost-efficient',
  'deepseek-v4-pro':   'V4 Pro — highest quality',
};

let llmConfig = { provider: 'deepseek', model: 'deepseek-v4-flash' };

async function loadLLMConfig() {
  try {
    const res  = await fetch('/api/llm-config');
    const data = await res.json();
    llmConfig.provider = data.provider || 'deepseek';
    llmConfig.model    = data.model    || 'deepseek-v4-flash';
  } catch (e) {
    console.warn('Could not load LLM config:', e);
  }
}

async function saveLLMConfig() {
  try {
    const res = await fetch('/api/llm-config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ provider: llmConfig.provider, model: llmConfig.model }),
    });
    const data = await res.json();
    if (!data.success) showToast('Model switch failed: ' + data.error, 'error', 4000);
  } catch (e) {
    showToast('Could not reach server', 'error', 3000);
  }
}

function settingsSetProvider(provider) {
  llmConfig.provider = provider;
  // Default to first model for that provider
  llmConfig.model = (PROVIDER_MODELS[provider] || [])[0] || '';
  _renderProviderUI();
}

function settingsSetModel(model) {
  llmConfig.model = model;
  _renderModelUI();
}

function _renderProviderUI() {
  ['openai','deepseek'].forEach(p => {
    const btn = $('stg-provider-' + p);
    if (btn) btn.classList.toggle('stg-active', llmConfig.provider === p);
  });
  _renderModelUI();
}

function _renderModelUI() {
  const row = $('stg-model-row');
  if (!row) return;
  const models = PROVIDER_MODELS[llmConfig.provider] || [];
  row.innerHTML = models.map(m => `
    <button class="stg-model-btn ${llmConfig.model === m ? 'stg-active' : ''}"
            onclick="settingsSetModel('${m}')">
      <span class="stg-model-name">${m}</span>
      <span class="stg-model-desc">${PROVIDER_LABELS[m] || ''}</span>
    </button>
  `).join('');
}

// ── App Settings ─────────────────────────────────────────────
const DEFAULT_SETTINGS = {
  scrollSpeed:          3,
  themeMode:            'dark',
  textSize:             'medium',
  autoFinishPractice:   true,
  autoStartQuestion:    true,
  silenceThresholdMs:   isAndroid ? 2000 : 3000
};
let appSettings = { ...DEFAULT_SETTINGS };
const THEME_COLORS = {
  dark: '#0b0e17',
  light: '#eef4fb'
};

function loadSettings() {
  try {
    const saved = localStorage.getItem('interviewai_settings');
    if (saved) appSettings = { ...DEFAULT_SETTINGS, ...JSON.parse(saved) };
  } catch (e) {}
  applySettings();
}

function saveSettings() {
  try {
    localStorage.setItem('interviewai_settings', JSON.stringify(appSettings));
  } catch (e) {}
}

function applyTheme() {
  const theme = appSettings.themeMode === 'light' ? 'light' : 'dark';
  document.documentElement.dataset.theme = theme;

  const themeColorMeta = document.querySelector('meta[name="theme-color"]');
  if (themeColorMeta) {
    themeColorMeta.setAttribute('content', THEME_COLORS[theme] || THEME_COLORS.dark);
  }
}

function applySettings() {
  applyTheme();
  document.body.classList.remove('text-small', 'text-medium', 'text-large');
  document.body.classList.add('text-' + (appSettings.textSize || 'medium'));
  document.querySelectorAll('.scroll-speed-input').forEach(el => {
    el.value = appSettings.scrollSpeed;
  });
  const lbl = $('scroll-speed-label');
  const labels = { 1:'Very Slow', 2:'Slow', 3:'Normal', 4:'Fast', 5:'Very Fast' };
  if (lbl) lbl.textContent = labels[appSettings.scrollSpeed] || 'Normal';
}

function toggleSettingsModal() {
  const modal = $('settings-modal');
  if (!modal) return;
  const isOpen = modal.style.display === 'flex';
  modal.style.display = isOpen ? 'none' : 'flex';
  if (!isOpen) _populateSettingsModal();
}

function _populateSettingsModal() {
  const labels = { 1:'Very Slow', 2:'Slow', 3:'Normal', 4:'Fast', 5:'Very Fast' };

  // Refresh health status display
  _renderHealthStatus();

  // Provider + model
  _renderProviderUI();

  ['dark','light'].forEach(theme => {
    const btn = $('stg-theme-' + theme);
    if (btn) btn.classList.toggle('stg-active', appSettings.themeMode === theme);
  });
  ['small','medium','large'].forEach(size => {
    const btn = $('stg-text-' + size);
    if (btn) btn.classList.toggle('stg-active', appSettings.textSize === size);
  });
  const spd = $('stg-scroll-speed');
  if (spd) {
    spd.value = appSettings.scrollSpeed;
    const lbl = $('stg-scroll-label');
    if (lbl) lbl.textContent = labels[spd.value] || 'Normal';
  }
  const sil = $('stg-silence');
  if (sil) {
    sil.value = appSettings.silenceThresholdMs;
    const lbl = $('stg-silence-label');
    if (lbl) lbl.textContent = (appSettings.silenceThresholdMs / 1000).toFixed(1) + 's';
  }
  const autoFinish = $('stg-auto-finish');
  const autoStart  = $('stg-auto-start');
  if (autoFinish) autoFinish.checked = appSettings.autoFinishPractice;
  if (autoStart)  autoStart.checked  = appSettings.autoStartQuestion;
}

function settingsSetTheme(theme) {
  appSettings.themeMode = theme === 'light' ? 'light' : 'dark';
  ['dark','light'].forEach(mode => {
    const btn = $('stg-theme-' + mode);
    if (btn) btn.classList.toggle('stg-active', mode === appSettings.themeMode);
  });
  applyTheme();
}

function settingsSetTextSize(size) {
  appSettings.textSize = size;
  ['small','medium','large'].forEach(s => {
    const btn = $('stg-text-' + s);
    if (btn) btn.classList.toggle('stg-active', s === size);
  });
  applySettings();
}

async function saveSettingsFromModal() {
  const spd = $('stg-scroll-speed');
  if (spd) appSettings.scrollSpeed = parseInt(spd.value);
  const sil = $('stg-silence');
  if (sil) appSettings.silenceThresholdMs = parseInt(sil.value);
  const autoFinish = $('stg-auto-finish');
  const autoStart  = $('stg-auto-start');
  if (autoFinish) appSettings.autoFinishPractice = autoFinish.checked;
  if (autoStart)  appSettings.autoStartQuestion  = autoStart.checked;
  saveSettings();
  await saveLLMConfig();   // push provider/model change to server
  applySettings();
  toggleSettingsModal();
  showToast('✅ Settings saved!', 'success', 1500);
}

// ── Speech Analysis ───────────────────────────────────────────
const FILLER_WORDS = new Set([
  'um','uh','er','eh','hmm','hm',
  'like','basically','literally','right',
  'okay','well','actually'
]);

let analysis = {
  startTime:       null,
  words:           [],
  fillerCount:     0,
  speakSegments:   [],
  segStart:        null,
  pauseCount:      0,
  pauseTimer:      null,
  isSpeaking:      false,
  timerInterval:   null
};

// ── DOM Cache ─────────────────────────────────────────────────
const $ = id => document.getElementById(id);

function shouldHoldWakeLock() {
  return [
    STATE.RECORDING,
    STATE.QUESTION_READY,
    STATE.GENERATING,
    STATE.ANSWER_READY,
    STATE.ANSWERING,
    STATE.RESULTS
  ].includes(currentState);
}

async function requestWakeLock() {
  if (!('wakeLock' in navigator) || wakeLockSentinel || document.visibilityState !== 'visible') {
    return;
  }

  try {
    wakeLockSentinel = await navigator.wakeLock.request('screen');
    wakeLockSentinel.addEventListener('release', () => {
      wakeLockSentinel = null;
      if (shouldHoldWakeLock() && document.visibilityState === 'visible') {
        requestWakeLock();
      }
    });
    console.log('Screen wake lock active');
  } catch (e) {
    console.warn('Wake lock request failed:', e);
  }
}

async function releaseWakeLock() {
  if (!wakeLockSentinel) return;
  try {
    await wakeLockSentinel.release();
  } catch (e) {
    console.warn('Wake lock release failed:', e);
  } finally {
    wakeLockSentinel = null;
  }
}

function syncWakeLock() {
  if (shouldHoldWakeLock()) {
    requestWakeLock();
  } else {
    releaseWakeLock();
  }
}

// ── Sync body classes and UI chrome based on current state ───
function syncUI() {
  const active = currentState !== STATE.IDLE;
  const practicing = currentState === STATE.ANSWERING;

  // Hide/show fixed profile bar + nav header
  document.body.classList.toggle('interview-active', active);
  document.body.classList.toggle('practicing', practicing);
}

// ─────────────────────────────────────────────────────────────
// STEP PROGRESS
// ─────────────────────────────────────────────────────────────
const STEP_MAP = {
  [STATE.IDLE]:           1,
  [STATE.RECORDING]:      1,
  [STATE.QUESTION_READY]: 1,
  [STATE.GENERATING]:     2,
  [STATE.ANSWER_READY]:   2,
  [STATE.ANSWERING]:      3,
  [STATE.RESULTS]:        4
};

// Step mapping (Answer section removed):
//   1 = Question  2 = Practice  3 = Results
// Old code called steps 1-4; remap via this function so callers stay unchanged.
const _STEP_REMAP = { 1:1, 2:2, 3:2, 4:3 }; // old→new

function updateStepProgress(oldStep) {
  const step = _STEP_REMAP[oldStep] ?? oldStep;
  document.querySelectorAll('.step-node').forEach(n => {
    const s = parseInt(n.dataset.step);
    n.classList.remove('active','done');
    if (s === step) n.classList.add('active');
    else if (s < step) n.classList.add('done');
  });
  document.querySelectorAll('.step-connector').forEach(c => {
    const s = parseInt(c.dataset.after);
    c.classList.toggle('done', s < step);
  });
}

// ─────────────────────────────────────────────────────────────
// PROFILE MANAGEMENT
// ─────────────────────────────────────────────────────────────

async function loadProfile() {
  try {
    const res = await fetch('/api/profile');
    const data = await res.json();
    if (data.success) {
      userProfile = data.profile;
      // Update form fields if modal exists
      const fields = ['name', 'skills', 'experience', 'projects', 'job_context', 'context'];
      fields.forEach(field => {
        const el = document.getElementById(`profile-${field}`);
        if (el) el.value = userProfile[field] || '';
      });
    }
  } catch (e) {
    console.warn('Failed to load profile:', e);
  }
}

async function saveProfile() {
  const fields = ['name', 'skills', 'experience', 'projects', 'job_context', 'context'];
  const data = {};
  fields.forEach(field => {
    const el = document.getElementById(`profile-${field}`);
    if (el) data[field] = el.value;
  });
  
  try {
    const res = await fetch('/api/profile', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data)
    });
    const result = await res.json();
    if (result.success) {
      userProfile = result.profile;
      showToast('✅ Profile saved!', 'success');
      toggleProfileModal();
    }
  } catch (e) {
    showToast('Failed to save profile', 'error');
  }
}

// Update toggleProfileModal function to handle display property
function toggleProfileModal() {
  const modal = document.getElementById('profile-modal');
  if (!modal) return;
  const isOpen = modal.style.display === 'flex';
  modal.style.display = isOpen ? 'none' : 'flex';
  if (!isOpen) loadProfile();
}

// ─────────────────────────────────────────────────────────────
// VIEW MANAGEMENT
// ─────────────────────────────────────────────────────────────
function showView(viewId) {
  ['view-record','view-answer','view-results'].forEach(id => {
    const el = $(id);
    if (el) el.classList.toggle('hidden', id !== viewId);
  });

  const wrapper = $('app-main');
  if (wrapper) {
    wrapper.style.padding = (viewId === 'view-answer') ? '0' : '';
    wrapper.style.maxWidth = '';
  }
}

// ─────────────────────────────────────────────────────────────
// STEP 1 — RECORD QUESTION
// ─────────────────────────────────────────────────────────────

function stopQuestionSilenceDetection() {
  clearInterval(questionEndTimer);
  questionEndTimer = null;
  clearTimeout(questionFinalizeTimer);
  questionFinalizeTimer = null;
}

function buildPreparedAnswerKey(question, jobContext = userProfile.job_context || '') {
  return `${(question || '').trim().toLowerCase()}::${(jobContext || '').trim().toLowerCase()}`;
}

function clearPendingQuestionGeneration() {
  clearTimeout(autoGenerateQuestionTimer);
  autoGenerateQuestionTimer = null;
}

function clearAutoNextQuestionTimer() {
  clearTimeout(autoNextQuestionTimer);
  autoNextQuestionTimer = null;
}

function clearPreparedAnswerState({ keepCachedAnswer = false } = {}) {
  prepareAnswerPromise = null;
  preparedAnswerKey = '';
  if (!keepCachedAnswer) {
    preCachedAnswer = null;
  }
}

function scheduleQuestionGeneration(question, delayMs = 120) {
  clearPendingQuestionGeneration();
  const expectedQuestion = (question || '').trim();
  if (!expectedQuestion) return;

  autoGenerateQuestionTimer = setTimeout(() => {
    autoGenerateQuestionTimer = null;
    if (currentState === STATE.QUESTION_READY && currentQuestion === expectedQuestion) {
      generateAndPractice(expectedQuestion);
    }
  }, delayMs);
}

function requestPreparedAnswer(question = currentQuestion, { force = false } = {}) {
  const normalizedQuestion = (question || '').trim();
  const jobContext = userProfile.job_context || '';
  const key = buildPreparedAnswerKey(normalizedQuestion, jobContext);

  if (normalizedQuestion.length < 10) return Promise.resolve(null);

  if (!force) {
    if (preCachedAnswer?.key === key && preCachedAnswer.answer) {
      return Promise.resolve(preCachedAnswer);
    }
    if (preparedAnswerKey === key && prepareAnswerPromise) {
      return prepareAnswerPromise;
    }
  }

  preparedAnswerKey = key;
  prepareAnswerPromise = fetch('/api/prepare-answer', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question: normalizedQuestion, job_context: jobContext })
  })
    .then(async res => {
      let data = {};
      try { data = await res.json(); } catch (_) {}
      if (!res.ok) {
        throw new Error(data.error || `Prepare failed (${res.status})`);
      }
      if (data.pending) return null;
      if (!data.success || !data.answer) return null;
      const prepared = {
        key,
        answer: data.answer,
        generation: data.generation || null
      };
      if (preparedAnswerKey === key) {
        preCachedAnswer = prepared;
      }
      return prepared;
    })
    .catch(err => {
      console.warn('Prepared answer request failed:', err);
      return null;
    })
    .finally(() => {
      if (preparedAnswerKey === key) {
        prepareAnswerPromise = null;
      }
    });

  return prepareAnswerPromise;
}

async function waitForPreparedAnswer(question, timeoutMs = 1400) {
  const key = buildPreparedAnswerKey(question, userProfile.job_context || '');
  if (preCachedAnswer?.key === key && preCachedAnswer.answer) {
    return preCachedAnswer;
  }
  if (preparedAnswerKey !== key || !prepareAnswerPromise) {
    return null;
  }

  return Promise.race([
    prepareAnswerPromise.catch(() => null),
    new Promise(resolve => setTimeout(() => resolve(null), timeoutMs))
  ]);
}

function getFullQuestionTranscript() {
  return `${liveTranscript} ${interimTranscript}`.replace(/\s+/g, ' ').trim();
}

function commitInterimTranscript() {
  const tail = interimTranscript.trim();
  if (!tail) return;
  liveTranscript = `${liveTranscript} ${tail}`.replace(/\s+/g, ' ').trim();
  interimTranscript = '';
  const ft = $('final-text');
  if (ft) ft.textContent = liveTranscript;
  const it = $('interim-text');
  if (it) it.textContent = '';
}

function ensureQuestionRecognizerReady() {
  if (!questionRecog) {
    questionRecog = initQuestionRecognition();
  }
  return questionRecog;
}

function armQuestionFinalize(expectedThresholdMs) {
  if (questionFinalizeTimer) return;
  clearTimeout(questionFinalizeTimer);
  questionFinalizeTimer = setTimeout(() => {
    questionFinalizeTimer = null;
    if (currentState !== STATE.RECORDING) return;
    const lastSpeechAt = questionRecog?._lastSpeechAt || 0;
    const silenceDuration = Date.now() - lastSpeechAt;
    if (silenceDuration < expectedThresholdMs) return;
    onQuestionEndDetected();
  }, QUESTION_END_GRACE_MS);
}

// Only fire when the transcript actually looks like a question —
// prevents capturing brief interviewer summaries before the real question.
function looksLikeQuestion(text) {
  if (!text || text.trim().length < 15) return false;
  const t = text.trim().toLowerCase();
  if (t.includes('?')) return true;
  const starters = [
    'what','how','why','when','where','who','which',
    'can you','could you','would you','should you',
    'do you','did you','have you','are you','were you','will you',
    'is there','are there',
    'tell me','describe','explain','walk me','talk me','share','give me',
    "what's","how's","who's"
  ];
  if (starters.some(s => t.startsWith(s))) return true;
  const mid = [' what ',' how ',' why ',' where ',' who ',' which ',' when '];
  if (mid.some(s => t.includes(s))) return true;
  return false;
}

function startQuestionSilenceDetection() {
  stopQuestionSilenceDetection();
  let lastSpeechTime = Date.now();

  questionRecog._markSpeech = () => {
    lastSpeechTime = Date.now();
    questionRecog._lastSpeechAt = lastSpeechTime;
    clearTimeout(questionFinalizeTimer);
    questionFinalizeTimer = null;
  };
  questionRecog._lastSpeechAt = lastSpeechTime;

  const threshold = Math.max(appSettings.silenceThresholdMs || silenceThreshold, isAndroid ? 2300 : 3000);

  questionEndTimer = setInterval(() => {
    const silenceDuration = Date.now() - lastSpeechTime;
    const transcript = getFullQuestionTranscript();
    const wordCount = transcript.split(/\s+/).filter(Boolean).length;
    let effectiveThreshold = threshold;
    if (wordCount >= 18) effectiveThreshold += isAndroid ? 450 : 700;
    if (wordCount >= 30) effectiveThreshold += 400;
    if (
      currentState === STATE.RECORDING &&
      transcript.length > 10 &&
      silenceDuration >= effectiveThreshold &&
      looksLikeQuestion(transcript)
    ) {
      console.log('Question end detected after', silenceDuration, 'ms — validated');
      armQuestionFinalize(effectiveThreshold);
    }
  }, 250);
}

async function onQuestionEndDetected() {
  const question = getFullQuestionTranscript();
  if (question.length <= 10) return;

  stopQuestionSilenceDetection();
  currentQuestion = question;
  stopRecording(true);
}

function updateGenerationMetrics(generation = null) {
  currentGeneration = generation || null;
  if (generation) {
    console.log('Generation stats:', generation);
  }
  const secondsEl = $('gen-seconds');
  const firstTokenEl = $('gen-first-token');
  const tokenEl = $('gen-tokens');

  if (!secondsEl || !firstTokenEl || !tokenEl) return;

  secondsEl.textContent = generation?.seconds != null ? `${generation.seconds}s` : '—';
  firstTokenEl.textContent = generation?.first_token_seconds != null ? `${generation.first_token_seconds}s` : '—';
  tokenEl.textContent = generation?.total_tokens != null ? generation.total_tokens : '—';
}

function clearAutoAnswerTimers() {
  clearTimeout(autoAnswerStartTimer);
  clearTimeout(autoAnswerFinishTimer);
  autoAnswerStartTimer = null;
  autoAnswerFinishTimer = null;
}

function togglePracticeQuestion(forceVisible = null) {
  const questionEl = $('practice-question');
  const btn = $('btn-toggle-question');
  if (!questionEl || !btn) return;

  practiceQuestionVisible = forceVisible == null ? !practiceQuestionVisible : forceVisible;
  questionEl.classList.toggle('hidden', !practiceQuestionVisible);
  btn.textContent = practiceQuestionVisible ? 'Hide Question' : 'Show Question';
}

function scheduleAutoStartAnswering(delayMs = 700) {
  clearTimeout(autoAnswerStartTimer);
  autoAnswerStartTimer = setTimeout(() => {
    autoAnswerStartTimer = null;
    if (currentState === STATE.ANSWER_READY && currentAnswer) {
      startAnswering();
    }
  }, delayMs);
}

// ── Speech-aware auto-finish ──────────────────────────────────
//
// Problem: onspeechend fires on every inter-sentence pause (0.5–2 s).
// Old code armed a 2.2 s finish timer on each one — so any normal pause
// after scroll completed would end the session mid-answer.
//
// New model:
//  • Scroll auto-pauses when user stops speaking (onspeechend)
//    and auto-resumes when user speaks again (onspeechstart).
//    The scroll now tracks the user's real reading pace.
//  • "Done reading" is defined as: scroll complete AND 4.5 s of
//    CONTINUOUS silence — not just a sentence pause.
//  • Any speech during that 4.5 s resets the timer, so the user
//    can take as many inter-sentence pauses as they need.

let _smartFinishTimer       = null;
let _scrollFinished         = false;  // true only when AUTO-scroll reaches the end
let _speechEndedAt          = null;   // timestamp of last onspeechend
let _autoScrollFallbackTimer = null;  // fires if mic doesn't detect speech

// How long continuous silence after scroll-end = "done reading"
const DONE_READING_SILENCE_MS    = 4000;   // 4 s — comfortably longer than a sentence pause
const DONE_READING_NO_SPEECH_MS  = 8000;   // fallback if mic never fired

function _clearSmartFinish() {
  clearTimeout(_smartFinishTimer);
  _smartFinishTimer = null;
}

// Called when scroll finishes OR whenever speech ends after scroll finished.
// Starts (or resets) the done-reading silence countdown.
function _armDoneReadingTimer() {
  _clearSmartFinish();
  if (!appSettings.autoFinishPractice)  return;
  if (currentState !== STATE.ANSWERING) return;
  if (!_scrollFinished)                 return;
  if (!practicePlaybackStarted)         return;

  // Minimum time guard: the user must have been in practice for at least
  // 60% of the expected reading time. Prevents instant finish on short answers
  // or if scroll completes faster than reading pace.
  const wordCount    = currentAnswer.split(/\s+/).length;
  const minReadMs    = (wordCount / 120) * 60_000 * 0.6;  // 60% of 120 wpm pace
  const elapsedMs    = analysis.startTime ? (Date.now() - analysis.startTime) : 0;
  if (elapsedMs < minReadMs) {
    const remaining = minReadMs - elapsedMs;
    console.log('[DoneReading] Min read time not met, waiting', Math.round(remaining), 'ms more');
    _smartFinishTimer = setTimeout(() => {
      _smartFinishTimer = null;
      if (currentState === STATE.ANSWERING && _scrollFinished) _armDoneReadingTimer();
    }, remaining);
    return;
  }

  const delay = _speechEndedAt ? DONE_READING_SILENCE_MS : DONE_READING_NO_SPEECH_MS;
  console.log('[DoneReading] Silence countdown:', delay, 'ms');

  _smartFinishTimer = setTimeout(() => {
    _smartFinishTimer = null;
    if (analysis.isSpeaking) {
      console.log('[DoneReading] Speech restarted — aborting');
      return;
    }
    if (currentState === STATE.ANSWERING) {
      console.log('[DoneReading] Done — finishing');
      stopAnswering();
    }
  }, delay);
}

// Legacy shim used when the answer fits on one screen (no scroll needed).
function scheduleAutoFinishAnswering(delayMs = 3500) {
  if (!appSettings.autoFinishPractice) return;
  _clearSmartFinish();
  _smartFinishTimer = setTimeout(() => {
    _smartFinishTimer = null;
    if (currentState === STATE.ANSWERING) {
      _scrollFinished = true;
      _armDoneReadingTimer();
    }
  }, delayMs);
}

function getAutoFinishDelayMs() {
  if (isAndroid) {
    return Math.max(5000, Math.min(scrollDurationMs * 0.2, 12000));
  }

  return Math.max(9000, Math.min(scrollDurationMs * 0.3, 20000));
}

// activateAnswerState removed — answer section no longer exists.
// generateAndPractice() handles everything directly.
function activateAnswerState() { return false; } // no-op shim

function initQuestionRecognition() {
  if (!SpeechRecognition) {
    showToast('⚠️ Speech recognition not supported. Use Chrome or Edge.', 'error', 5000);
    return null;
  }

  const r = new SpeechRecognition();
  r.continuous = !isAndroid;
  r.interimResults = true;
  r.lang = 'en-US';
  r.maxAlternatives = 1;
  
  r.onstart = () => {
    questionRecognitionActive = true;
    // Only start silence detection on the FIRST onstart, not on session restarts.
    // Restarted sessions share the same silence timer via questionRecog._markSpeech.
    if (!questionEndTimer) {
      startQuestionSilenceDetection();
    }
    console.log('Question recognition started, timer active:', !!questionEndTimer);
  };

  r.onresult = event => {
    if (typeof r._markSpeech === 'function') r._markSpeech();
    
    let interim = '';
    let newFinals = '';
    
    for (let i = event.resultIndex; i < event.results.length; i++) {
      const result = event.results[i];
      const transcript = result[0].transcript.trim();
      
      if (result.isFinal) {
        newFinals += transcript + ' ';
      } else {
        interim += transcript;
      }
    }

    if (newFinals) {
      liveTranscript += newFinals;
    }

    interimTranscript = interim.trim();
    currentQuestion = getFullQuestionTranscript();

    $('final-text').textContent = liveTranscript.trim();
    $('interim-text').textContent = interimTranscript;

    if (currentQuestion.length > 2) {
      $('question-controls').classList.remove('hidden');
    }
  };

  r.onerror = e => {
    console.log('STT error:', e.error);

    if (e.error === 'aborted') {
      questionRecognitionActive = false;
      stopQuestionSilenceDetection();
      return;
    }

    questionRecognitionActive = false;
    stopQuestionSilenceDetection();
    currentState = STATE.IDLE;
    manuallyStopping = false;
    $('btn-record').classList.remove('recording');
    $('mic-hint').textContent = 'Tap to start listening';
    $('mic-hint').classList.remove('recording');

    if (e.error === 'not-allowed') {
      showToast('Microphone access denied.', 'error');
    } else if (e.error === 'audio-capture') {
      showToast('No microphone was found for speech recognition.', 'error');
    } else {
      showToast('Listening error: ' + e.error, 'error');
    }
  };

  r.onend = () => {
    questionRecognitionActive = false;

    if (currentState === STATE.RECORDING && !manuallyStopping) {
      // Before restarting, "finalize" any interim text that was in-flight.
      // Chrome discards unfinished interim results on session end — this
      // preserves them so no words are lost during the restart gap.
      if (interimTranscript.trim()) {
        liveTranscript = (liveTranscript + ' ' + interimTranscript).trim();
        interimTranscript = '';
        const ft = $('final-text');
        if (ft) ft.textContent = liveTranscript;
        const it = $('interim-text');
        if (it) it.textContent = '';
      }

      // Restart as fast as possible: 30ms desktop, 150ms Android
      setTimeout(() => {
        if (currentState === STATE.RECORDING && !manuallyStopping) {
          try { r.start(); }
          catch (e) { console.warn('Failed to restart STT:', e); }
        }
      }, isAndroid ? 150 : 30);
    }
  };

  r.cleanStop = () => {
    questionRecognitionActive = false;
    stopQuestionSilenceDetection();
    try {
      r.stop();
    } catch (e) {
      console.warn('Error stopping:', e);
    }
  };

  return r;
}

function startRecording() {
  console.log('startRecording called. Current state:', currentState);
  
  // If already recording, stop instead
  if (currentState === STATE.RECORDING) {
    console.log('Already recording, stopping...');
    stopRecording();
    return;
  }

  // Prevent starting during cleanup
  if (manuallyStopping) {
    console.log('Still cleaning up, please wait...');
    return;
  }

  currentState = STATE.RECORDING;
  manuallyStopping = false;
  clearAutoNextQuestionTimer();
  clearPendingQuestionGeneration();
  clearPreparedAnswerState();
  syncWakeLock(); syncUI();

  // Clear transcripts
  liveTranscript = '';
  interimTranscript = '';
  currentQuestion = '';

  // Update UI
  $('final-text').textContent = '';
  $('interim-text').textContent = '';
  $('btn-record').classList.add('recording');
  $('mic-hint').textContent = 'Listening… tap again to stop';
  $('mic-hint').classList.add('recording');
  $('transcript-box').classList.remove('hidden');
  $('question-controls').classList.add('hidden');
  $('transcript-placeholder').classList.add('hidden');

  try {
    // Pre-warm was done at page load; skip redundant getUserMedia call.
    // Reuse the pre-initialized recognizer if available.
    questionRecog = ensureQuestionRecognizerReady();
    
    if (!questionRecog) {
      throw new Error('Speech recognition unavailable');
    }

    if (questionRecognitionActive) {
      return;
    }

    questionRecog.start();
    console.log('Recording started successfully');

  } catch (e) {
    if (e.name === 'InvalidStateError') {
      console.warn('Recreating recognizer after InvalidStateError');
      try {
        questionRecog = initQuestionRecognition();
        if (!questionRecog) {
          throw new Error('Speech recognition unavailable');
        }
        questionRecog.start();
        console.log('Recording started after recognizer reset');
        return;
      } catch (retryError) {
        e = retryError;
      }
    }

    console.error('Failed to start recording:', e);
    currentState = STATE.IDLE;
    manuallyStopping = false;
    syncWakeLock(); syncUI();
    $('btn-record').classList.remove('recording');
    $('mic-hint').textContent = 'Tap to start listening';
    $('mic-hint').classList.remove('recording');
    
    if (e.name === 'NotAllowedError' || e.message.includes('denied')) {
      showToast('Microphone blocked. Please check browser permissions.', 'error', 5000);
    } else {
      showToast('Error: ' + e.message, 'error');
    }
  }
}

function stopRecording(autoStop = false) {
  console.log('stopRecording called. Auto:', autoStop);
  
  if (manuallyStopping && !autoStop) return;
  
  manuallyStopping = true;
  stopQuestionSilenceDetection();
  commitInterimTranscript();

  if (questionRecog && questionRecognitionActive) {
    questionRecog.cleanStop();
  }

  questionRecognitionActive = false;
  currentState = STATE.QUESTION_READY;
  syncWakeLock(); syncUI();
  
  $('btn-record').classList.remove('recording');
  $('mic-hint').textContent = 'Tap to record again';
  $('mic-hint').classList.remove('recording');

  const text = getFullQuestionTranscript();

  if (text.length > 2) {
    currentQuestion = text;
    $('final-text').textContent = liveTranscript.trim();
    $('interim-text').textContent = interimTranscript;
    $('question-controls').classList.remove('hidden');

    if (looksLikeQuestion(text)) {
      requestPreparedAnswer(text);
      scheduleQuestionGeneration(text, autoStop ? 80 : 650);
      showToast(autoStop ? '✅ Question captured. Generating answer…' : '✅ Question captured. Generating answer…', 'success');
    } else if (autoStop) {
      showToast('✅ Question captured!', 'success');
    }
  } else if (!autoStop) {
    showToast('No speech detected. Please try again.', 'error');
    currentState = STATE.IDLE;
  }

  setTimeout(() => {
    manuallyStopping = false;
  }, 500);
}

function rerecordQuestion() {
  console.log('rerecordQuestion called');
  clearAutoNextQuestionTimer();
  clearPendingQuestionGeneration();
  clearPreparedAnswerState();
  
  // Stop current recognition
  if (questionRecog) {
    questionRecog.cleanStop();
  }

  currentState = STATE.IDLE;
  manuallyStopping = false;
  
  // Clear everything
  liveTranscript = '';
  interimTranscript = '';
  currentQuestion = '';
  
  $('final-text').textContent = '';
  $('interim-text').textContent = '';
  $('question-controls').classList.add('hidden');
  $('transcript-placeholder').classList.remove('hidden');
  
  // Small delay then start new recording
  setTimeout(() => {
    startRecording();
  }, 300);
}

// ─────────────────────────────────────────────────────────────
// GENERATE + PRACTICE (answer streams directly into practice view)
// ─────────────────────────────────────────────────────────────
async function generateAndPractice(questionOverride = null) {
  const question = (questionOverride || currentQuestion || '').trim();
  if (!question || currentState === STATE.GENERATING) return;
  currentQuestion = question;
  const jobContext = userProfile.job_context || '';
  const preparedKey = buildPreparedAnswerKey(question, jobContext);
  const sessionId = ++generationSessionId;
  clearPendingQuestionGeneration();

  // Immediately prevent double-tap and show busy state on the button
  const genBtn = $('btn-generate');
  if (genBtn) {
    genBtn.disabled     = true;
    genBtn.textContent  = 'Generating… ⟳';
  }

  currentState = STATE.GENERATING;
  syncWakeLock(); syncUI();
  updateStepProgress(2);

  showView('view-answer');
  $('reading-question-text').textContent = question;

  const readingZone = $('answer-reading-zone');
  const textEl      = $('answer-reading-text');
  textEl.textContent = '';

  // Hide overlay — typewriter replaces it
  const overlay = $('practice-loading-overlay');
  if (overlay) overlay.classList.add('hidden');

  // Blinking cursor while generating
  const cursor = document.createElement('span');
  cursor.id          = 'gen-cursor';
  cursor.textContent = '▋';
  cursor.style.cssText = 'opacity:1;animation:blink 0.8s step-end infinite;';
  textEl.appendChild(cursor);

  // Reset practice state
  readingZone.scrollTop   = 0;
  scrollPaused            = false;
  scrollProgress          = 0;
  practicePlaybackStarted = false;
  _scrollFinished         = false;
  _speechEndedAt          = null;
  clearTimeout(_autoScrollFallbackTimer);
  _autoScrollFallbackTimer = null;
  _clearSmartFinish();
  togglePracticeQuestion(false);
  resetAnalysis();
  $('live-timer').textContent          = '0:00';
  $('btn-pause-scroll').textContent    = '⏸ Pause';
  $('btn-pause-scroll').dataset.paused = '0';

  let fullAnswer   = '';
  let generation   = null;

  try {
    const preparedAnswer = await waitForPreparedAnswer(question, 1400);
    if (sessionId !== generationSessionId) return;

    if (preparedAnswer?.answer && preparedAnswer.key === preparedKey) {
      currentAnswer = preparedAnswer.answer;
      currentGeneration = preparedAnswer.generation || null;
      updateGenerationMetrics(currentGeneration);
      textEl.textContent = currentAnswer;
      readingZone.scrollTop = 0;

      currentState = STATE.ANSWERING;
      syncWakeLock(); syncUI();
      updateStepProgress(3);
      setTimeout(() => {
        if (sessionId === generationSessionId && currentState === STATE.ANSWERING) {
          startAnswerRecognition();
        }
      }, isAndroid ? 500 : 100);
      return;
    }

    const res = await fetch('/api/generate-answer', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body:    JSON.stringify({ question, job_context: jobContext, stream: true })
    });

    if (!res.ok) {
      let msg = `Request failed (${res.status})`;
      try { const d = await res.json(); msg = d.error || msg; } catch (_) {}
      throw new Error(msg);
    }

    const reader  = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer    = '';

    while (true) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const payload = line.slice(6).trim();
        if (!payload) continue;
        let data;
        try { data = JSON.parse(payload); } catch { continue; }
        if (data.error) throw new Error(data.error);

        if (data.provider_fallback) {
          showToast(
            `⚠️ Provider unavailable — switched to ${data.provider_fallback} for this session`,
            'warning', 5000
          );
          // Sync frontend config so Settings panel reflects the switch
          llmConfig.provider = data.provider_fallback;
          if (data.model) llmConfig.model = data.model;
          _renderProviderUI();
          continue;
        }

        if (data.content) {
          fullAnswer += data.content;
          // Typewriter: remove cursor, update text, re-add cursor AT THE END
          // Keep scrollTop = 0 so the user can READ from the top as text appears.
          // Text grows downward into view — nothing scrolls away.
          const c = $('gen-cursor');
          if (c) c.remove();
          textEl.textContent = fullAnswer;
          const newCursor = document.createElement('span');
          newCursor.id            = 'gen-cursor';
          newCursor.textContent   = '▋';
          newCursor.style.cssText = 'opacity:1;animation:blink 0.8s step-end infinite;color:var(--teal);';
          textEl.appendChild(newCursor);
          // DO NOT touch readingZone.scrollTop — let user see from the top
        }
        if (data.done) {
          currentAnswer   = data.full_answer || fullAnswer;
          generation      = data.generation  || null;
          preCachedAnswer = { key: preparedKey, answer: currentAnswer, generation };
          updateGenerationMetrics(generation);
        }
      }
      if (done) break;
    }

    if (sessionId !== generationSessionId) return;

    // Remove cursor, set clean final text, scroll to top
    const c = $('gen-cursor');
    if (c) c.remove();
    if (currentAnswer) textEl.textContent = currentAnswer;
    readingZone.scrollTop = 0;

    currentState = STATE.ANSWERING;
    syncWakeLock(); syncUI();
    updateStepProgress(3);

    setTimeout(() => startAnswerRecognition(), isAndroid ? 500 : 100);

  } catch (e) {
    if (sessionId !== generationSessionId) return;
    const c = $('gen-cursor');
    if (c) c.remove();
    if (textEl) textEl.textContent = '';
    // Reset button unconditionally so user can retry manually
    const genBtnErr = $('btn-generate');
    if (genBtnErr) {
      genBtnErr.disabled    = false;
      genBtnErr.textContent = 'Generate Answer →';
    }
    // Make sure question-controls are visible so user can tap the button
    const controls = $('question-controls');
    if (controls) controls.classList.remove('hidden');
    currentState = STATE.QUESTION_READY;
    syncWakeLock(); syncUI();
    showView('view-record');
    updateStepProgress(1);
    showToast('⚠️ ' + (e.message || 'Generation failed — tap Generate Answer to retry'), 'error', 5000);
  }
}

// ─────────────────────────────────────────────────────────────
// STEP 3 — ANSWERING MODE (auto-scroll + speech analysis)
// ─────────────────────────────────────────────────────────────
function startAnswering() {
  clearAutoAnswerTimers();
  currentState = STATE.ANSWERING;
  syncWakeLock(); syncUI();
  updateStepProgress(3);
  showView('view-answer');
  togglePracticeQuestion(false);

  $('reading-question-text').textContent = currentQuestion;
  $('answer-reading-text').textContent   = currentAnswer;
  const zone = $('answer-reading-zone');
  zone.scrollTop = 0;
  scrollPaused   = false;
  scrollProgress = 0;
  practicePlaybackStarted = false;

  resetAnalysis();
  _scrollFinished    = false;
  _speechEndedAt     = null;
  
  _clearSmartFinish();
  $('live-timer').textContent = '0:00';
  
  // Wait for the user to start speaking before scrolling.
  setTimeout(() => {
    startAnswerRecognition();
  }, isAndroid ? 500 : 100);

  $('btn-pause-scroll').textContent = '⏸ Pause';
  $('btn-pause-scroll').dataset.paused = '0';
  showToast('Start reading aloud and auto-scroll will begin.', 'info', 2200);
}

// ── Auto-scroll ──────────────────────────────────────────────
function getScrollSpeed() {
  return appSettings.scrollSpeed || 3;
}

function beginAutoScroll() {
  cancelAnimationFrame(scrollRAF);
  clearInterval(scrollInterval);
  scrollInterval = null;

  const zone = $('answer-reading-zone');
  if (!zone) return;

  const totalScroll = zone.scrollHeight - zone.clientHeight;

  if (totalScroll <= 0) {
    if (currentAnswer.trim()) {
      const retries = Number(zone.dataset.scrollRetry || '0');
      if (retries < 6) {
        zone.dataset.scrollRetry = String(retries + 1);
        setTimeout(() => beginAutoScroll(), 120);
        return;
      }
    }
    console.log('[Scroll] No scrolling needed — short answer');
    zone.dataset.scrollRetry = '0';
    _scrollFinished = true;
    scheduleAutoFinishAnswering(6000);
    return;
  }
  zone.dataset.scrollRetry = '0';

  const wpmMap = isAndroid
    ? { 1:90, 2:110, 3:130, 4:160, 5:200 }
    : { 1:60, 2:72,  3:88,  4:105, 5:125 };
  const wpm        = wpmMap[getScrollSpeed()] || 88;
  const wordCount  = currentAnswer.split(/\s+/).length;
  const durationMs = (wordCount / wpm) * 60_000;
  const pxPerMs    = totalScroll / durationMs;
  scrollDurationMs = durationMs;
  scrollStartTime = performance.now();
  scrollStartOffset = zone.scrollTop;

  console.log('[Scroll] words=', wordCount, 'wpm=', wpm,
    'duration=', Math.round(durationMs / 1000) + 's',
    'px/ms=', pxPerMs.toFixed(4));

  // ── Key design: track auto-scroll position privately ──────────
  // We advance `autoScrollPos` by pxPerMs*delta each frame.
  // We NEVER read zone.scrollTop for completion — only autoScrollPos.
  // This means the user manually scrolling to the bottom does NOT
  // trigger "done reading". Only the timer-driven animation does.
  //
  // If the user scrolls AHEAD of the auto-scroll, we don't move them
  // backward — the animation just catches up from autoScrollPos.

  let autoScrollPos  = zone.scrollTop;  // start where the zone currently is
  let lastTickAt     = performance.now();

  function finishScroll() {
    clearInterval(scrollInterval);
    scrollInterval = null;
    console.log('[Scroll] Auto-scroll complete');
    _scrollFinished = true;
    if (practicePlaybackStarted) {
      _armDoneReadingTimer();
    } else {
      console.log('[Scroll] Waiting for user to start reading...');
    }
  }

  scrollInterval = setInterval(() => {
    if (currentState !== STATE.ANSWERING) {
      clearInterval(scrollInterval);
      scrollInterval = null;
      return;
    }
    const now = performance.now();
    const delta = Math.max(16, now - lastTickAt);
    lastTickAt = now;

    if (scrollPaused) return;

    autoScrollPos = Math.min(autoScrollPos + pxPerMs * delta, totalScroll);

    if (zone.scrollTop < autoScrollPos) {
      zone.scrollTo({ top: autoScrollPos, behavior: 'auto' });
    }

    const progressBar = $('scroll-progress');
    if (progressBar) {
      progressBar.style.width = ((autoScrollPos / totalScroll) * 100) + '%';
    }

    if (autoScrollPos >= totalScroll) {
      finishScroll();
    }
  }, 32);
}

function easeInOutSine(t) {
  return -(Math.cos(Math.PI * t) - 1) / 2;
}

function toggleScrollPause() {
  scrollPaused = !scrollPaused;
  const btn = $('btn-pause-scroll');
  if (scrollPaused) {
    btn.textContent    = '▶ Resume';
    btn.dataset.paused = '1';
  } else {
    btn.textContent    = '⏸ Pause';
    btn.dataset.paused = '0';
    // Delta-time loop resumes automatically on next frame — nothing else needed
  }
}

// ── Analysis Recognition ─────────────────────────────────────
function initAnswerRecognition() {
  if (!SpeechRecognition) return null;
  const r = new SpeechRecognition();
  
  // Android needs different settings
  if (isAndroid) {
    r.continuous = false;
    r.interimResults = true;
    console.log('Answer recognition: Android mode (continuous=false)');
  } else {
    r.continuous = true;
    r.interimResults = true;
    console.log('Answer recognition: Desktop mode (continuous=true)');
  }
  
  r.lang = 'en-US';
  r.maxAlternatives = 1;

  r.onspeechstart = () => {
    // If scroll not started yet, start it now (speech detected)
    if (!practicePlaybackStarted) {
      practicePlaybackStarted = true;
      analysis.startTime = Date.now();
      clearTimeout(_autoScrollFallbackTimer);
      _autoScrollFallbackTimer = null;
      beginAutoScroll();
      startAnswerTimer();
    }

    _clearSmartFinish();
    analysis.segStart   = Date.now();
    analysis.isSpeaking = true;
    const ind = $('speech-ind');
    if (ind) ind.classList.add('active');
    clearTimeout(analysis.pauseTimer);
    analysis.pauseTimer = null;
  };

  r.onspeechend = () => {
    if (analysis.segStart) {
      analysis.speakSegments.push({ start: analysis.segStart, end: Date.now() });
      analysis.segStart = null;
    }
    analysis.isSpeaking = false;
    _speechEndedAt = Date.now();
    const ind = $('speech-ind');
    if (ind) ind.classList.remove('active');

    analysis.pauseTimer = setTimeout(() => { analysis.pauseCount++; }, 1500);

    // If auto-scroll already finished and user has started, begin countdown
    if (_scrollFinished && practicePlaybackStarted && appSettings.autoFinishPractice) {
      _armDoneReadingTimer();
    }
  };

  let processedCount = 0;

  r.onresult = event => {
    for (let i = processedCount; i < event.results.length; i++) {
      if (event.results[i].isFinal) {
        const raw   = event.results[i][0].transcript.toLowerCase().trim();
        const words = raw.split(/\s+/).filter(w => w.length > 0);
        analysis.words.push(...words);
        words.forEach(w => {
          if (FILLER_WORDS.has(w.replace(/[^a-z]/g, ''))) analysis.fillerCount++;
        });
        processedCount++;
        updateLiveMetrics();
      }
    }
  };

  r.onerror = e => {
    if (e.error !== 'no-speech' && e.error !== 'aborted') {
      console.warn('Answer STT error:', e.error);
    }
  };

  r.onend = () => {
    console.log('Answer recognition ended');
    if (currentState === STATE.ANSWERING) {
      processedCount = 0;
      // Restart after a delay on Android
      const restartDelay = isAndroid ? 500 : 100;
      setTimeout(() => {
        if (currentState === STATE.ANSWERING) {
          try { 
            r.start();
            console.log('Answer recognition restarted');
          } catch (e) {
            console.warn('Failed to restart answer recognition:', e);
          }
        }
      }, restartDelay);
    }
  };

  return r;
}

function startAnswerRecognition() {
  if (answerRecog) {
    try { answerRecog.stop(); } catch (_) {}
    answerRecog = null;
  }

  answerRecog = initAnswerRecognition();
  if (answerRecog) {
    try {
      answerRecog.start();
      console.log('Answer recognition started');
    } catch (e) {
      console.warn('Mic unavailable for analysis:', e.message);
    }
  }

  // ── Fallback: start scroll automatically if mic doesn't detect speech ──
  // This means the user can just read silently and the scroll still moves.
  // Speech recognition still runs in the background for WPM / filler analysis.
  clearTimeout(_autoScrollFallbackTimer);
  _autoScrollFallbackTimer = setTimeout(() => {
    _autoScrollFallbackTimer = null;
    if (!practicePlaybackStarted && currentState === STATE.ANSWERING) {
      console.log('[Scroll] Fallback timer fired — starting scroll without speech trigger');
      practicePlaybackStarted = true;
      analysis.startTime = Date.now();
      beginAutoScroll();
      startAnswerTimer();
    }
  }, 2500);
}

function stopAnswerRecognition() {
  clearTimeout(_autoScrollFallbackTimer);
  _autoScrollFallbackTimer = null;
  if (answerRecog) {
    try { answerRecog.stop(); } catch (_) {}
    answerRecog = null;
  }
  clearTimeout(analysis.pauseTimer);
  clearInterval(analysis.timerInterval);
  const ind = $('speech-ind');
  if (ind) ind.classList.remove('active');
}

// ── Timer ────────────────────────────────────────────────────
function startAnswerTimer() {
  clearInterval(analysis.timerInterval);
  analysis.timerInterval = setInterval(() => {
    const elapsed = Math.floor((Date.now() - analysis.startTime) / 1000);
    const m = Math.floor(elapsed / 60);
    const s = elapsed % 60;
    const timer = $('live-timer');
    if (timer) timer.textContent = `${m}:${s.toString().padStart(2,'0')}`;
    updateLiveMetrics();
  }, 1000);
}

function updateLiveMetrics() {
  const totalWords = analysis.words.length;
  const speakMs    = getTotalSpeakMs();
  const speakMin   = speakMs / 60000;
  const wpm        = speakMin > 0 ? Math.round(totalWords / speakMin) : 0;

  const liveWpm = $('live-wpm');
  const liveFillers = $('live-fillers');
  if (liveWpm) liveWpm.textContent = wpm > 0 ? wpm : '—';
  if (liveFillers) liveFillers.textContent = analysis.fillerCount;

  const chip = $('filler-chip');
  if (chip) chip.classList.toggle('warn', analysis.fillerCount > 4);
}

function getTotalSpeakMs() {
  let total = 0;
  analysis.speakSegments.forEach(s => { total += s.end - s.start; });
  if (analysis.segStart) total += Date.now() - analysis.segStart;
  return total;
}

// ─────────────────────────────────────────────────────────────
// STEP 4 — RESULTS (Auto-save & Auto-transition)
// ─────────────────────────────────────────────────────────────

function stopAnswering() {
  if (currentState !== STATE.ANSWERING) return;
  clearAutoAnswerTimers();
  _clearSmartFinish();
  _scrollFinished         = false;
  practicePlaybackStarted = false;
  clearTimeout(_autoScrollFallbackTimer);
  _autoScrollFallbackTimer = null;

  cancelAnimationFrame(scrollRAF);
  clearInterval(scrollInterval);
  scrollInterval = null;
  stopAnswerRecognition();

  showToast('📖 Reading complete!', 'success', 1500);

  // Go to results immediately — no artificial delay
  const scores = calculateScores();
  showResults(scores);
  autoSaveAndContinue(scores);
}

// Auto-save interview and prepare for next question
async function autoSaveAndContinue(scores) {
  // Show saving indicator
  const saveBtn = $('btn-save');
  if (saveBtn) {
    saveBtn.textContent = '⏳ Saving...';
    saveBtn.disabled = true;
  }
  
  try {
    const res = await fetch('/api/save-interview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: currentQuestion,
        ai_answer: currentAnswer,
        speech_analysis: scores,
        llm_generation: currentGeneration || {},
        notes: ($('notes-input')?.value) || '',
        duration: scores.durSec || 0
      })
    });
    
    const data = await res.json();
    
      if (data.success) {
      // Show success briefly
      showToast('✅ Interview saved!', 'success', 2000);
      
      if (saveBtn) {
        saveBtn.textContent = '✅ Saved!';
      }
      
      // Only auto-transition to next question if the setting is ON
      if (appSettings.autoStartQuestion) {
        // Keep the results visible briefly, then resume listening quickly.
        clearAutoNextQuestionTimer();
        autoNextQuestionTimer = setTimeout(() => {
          autoNextQuestionTimer = null;
          moveToNextQuestion();
        }, AUTO_NEXT_RESULTS_DELAY_MS);
      }
      
    } else {
      throw new Error(data.error || 'Save failed');
    }
  } catch (e) {
    console.error('Auto-save failed:', e);
    showToast('⚠️ Save failed: ' + e.message, 'error', 4000);
    
    if (saveBtn) {
      saveBtn.textContent = '💾 Save Interview';
      saveBtn.disabled = false;
    }
    
    // Still move to next question after error (don't block the flow)
    clearAutoNextQuestionTimer();
    autoNextQuestionTimer = setTimeout(() => {
      autoNextQuestionTimer = null;
      moveToNextQuestion();
    }, 1500);
  }
}

// Transition to next question
function moveToNextQuestion() {
  clearAutoAnswerTimers();
  clearAutoNextQuestionTimer();
  preCachedAnswer   = null;
  currentGeneration = null;

  newQuestion();
  ensureQuestionRecognizerReady();

  autoNextQuestionTimer = setTimeout(() => {
    autoNextQuestionTimer = null;
    showToast('🎤 Listening for next question…', 'info', 2000);
    startRecording();
  }, AUTO_NEXT_RECORDING_DELAY_MS);
}

// Auto-save without user interaction
async function autoSaveInterview(scores) {
  try {
    const res = await fetch('/api/save-interview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: currentQuestion,
        ai_answer: currentAnswer,
        speech_analysis: scores,
        llm_generation: currentGeneration || {},
        notes: '',
        duration: scores.durSec || 0
      })
    });
    const data = await res.json();
    if (data.success) {
      console.log('Interview auto-saved!');
      showToast('💾 Interview saved! Starting next question...', 'success', 3000);
      
      // Auto-start next question after delay
      setTimeout(() => {
        prepareNextQuestion();
      }, 2000);
    }
  } catch (e) {
    console.warn('Auto-save failed:', e);
  }
}

// Prepare for next question
function prepareNextQuestion() {
  // Clear cached answer
  preCachedAnswer = null;
  
  // Reset UI
  $('btn-generate').style.animation = '';
  $('btn-generate').textContent = 'Generate Answer';
  
  // Start new question
  newQuestion();
  
  // Auto-start listening
  setTimeout(() => {
    startRecording();
  }, 500);
}

// Toggle auto-save
function toggleAutoSave() {
  autoSaveEnabled = !autoSaveEnabled;
  showToast(
    autoSaveEnabled ? '✅ Auto-save: ON' : '❌ Auto-save: OFF', 
    'info', 
    2000
  );
}

function calculateScores() {
  const totalWords = analysis.words.length;
  const speakMin   = getTotalSpeakMs() / 60000;
  const wpm        = speakMin > 0 ? Math.round(totalWords / speakMin) : 0;
  const fillers    = analysis.fillerCount;
  const pauses     = analysis.pauseCount;
  const durSec     = Math.round((Date.now() - (analysis.startTime || Date.now())) / 1000);

  let confidence = 85;
  confidence -= Math.max(0, fillers - 2) * 4;
  confidence -= Math.min(pauses * 3, 18);
  if (wpm >= 110 && wpm <= 165) confidence += 7;
  else if (wpm > 0 && (wpm < 85 || wpm > 195)) confidence -= 8;
  confidence = Math.max(15, Math.min(100, Math.round(confidence)));

  const idealWpm = 130;
  let fluency = 100 - Math.abs((wpm || idealWpm) - idealWpm) * 0.55;
  fluency -= Math.min(pauses * 2.5, 18);
  fluency -= Math.min(fillers * 1.5, 12);
  fluency = Math.max(15, Math.min(100, Math.round(fluency)));

  return { confidence, fluency, wpm, totalWords, fillers, pauses, durSec };
}

function resetAnalysis() {
  clearTimeout(analysis.pauseTimer);
  clearInterval(analysis.timerInterval);
  analysis = {
    startTime:     null,
    words:         [],
    fillerCount:   0,
    speakSegments: [],
    segStart:      null,
    pauseCount:    0,
    pauseTimer:    null,
    isSpeaking:    false,
    timerInterval: null
  };
  $('live-wpm').textContent     = '—';
  $('live-fillers').textContent = '0';
  $('live-timer').textContent   = '0:00';
}

// ─────────────────────────────────────────────────────────────
// STEP 4 — RESULTS
// ─────────────────────────────────────────────────────────────
// Keep the manual save button functional but auto-save happens anyway
function showResults(scores) {
  updateStepProgress(4);
  showView('view-results');
  currentState = STATE.RESULTS;
  syncWakeLock(); syncUI();

  $('result-confidence').textContent = scores.confidence + '%';
  $('result-fluency').textContent    = scores.fluency + '%';
  $('result-wpm').textContent        = scores.wpm || '—';
  $('result-fillers').textContent    = scores.fillers;
  $('result-pauses').textContent     = scores.pauses;
  const m = Math.floor(scores.durSec / 60);
  const s = scores.durSec % 60;
  $('result-duration').textContent   = `${m}:${s.toString().padStart(2,'0')}`;
  $('result-words').textContent      = scores.totalWords;

  // Show a "next question" hint
  const saveBtn = $('btn-save');
  if (saveBtn) {
    saveBtn.textContent = '⏳ Auto-saving...';
    saveBtn.disabled = true;
  }
  
  // Add a countdown indicator if you want
  const resultsView = $('view-results');
  if (resultsView) {
    let countdownEl = document.getElementById('auto-next-countdown');
    if (!countdownEl) {
      countdownEl = document.createElement('div');
      countdownEl.id = 'auto-next-countdown';
      countdownEl.style.cssText = 'text-align:center;margin-top:16px;color:#666;font-size:14px;';
      resultsView.appendChild(countdownEl);
    }

    if (appSettings.autoStartQuestion) {
      let seconds = Math.max(1, Math.ceil(AUTO_NEXT_RESULTS_DELAY_MS / 1000));
      countdownEl.textContent = `Next question starts in ${seconds}s...`;

      const countdownInterval = setInterval(() => {
        seconds--;
        if (seconds > 0) {
          countdownEl.textContent = `Next question starts in ${seconds}s...`;
        } else {
          clearInterval(countdownInterval);
          countdownEl.textContent = 'Starting next question...';
        }
      }, 1000);
    } else {
      countdownEl.textContent = '';
    }
  }

  setTimeout(() => animateGauge('gauge-conf', scores.confidence), 100);
  setTimeout(() => animateGauge('gauge-flu',  scores.fluency),    200);

  $('notes-input').value = '';
  $('view-results').dataset.scores = JSON.stringify(scores);
}

function animateGauge(id, pct) {
  const fill = $(id);
  if (!fill) return;
  const circumference = 220;
  const offset = circumference - (circumference * Math.min(pct, 100) / 100);
  fill.style.strokeDashoffset = offset;
}

// ─────────────────────────────────────────────────────────────
// SAVE INTERVIEW
// ─────────────────────────────────────────────────────────────
// Manual save (for when user wants to save explicitly)
async function saveInterview() {
  const btn = $('btn-save');
  if (!btn) return;
  
  btn.disabled = true;
  btn.textContent = 'Saving…';

  const scoresRaw = $('view-results')?.dataset?.scores || '{}';
  let scores = {};
  try { scores = JSON.parse(scoresRaw); } catch (_) {}

  const notes = ($('notes-input')?.value) || '';

  try {
    const res = await fetch('/api/save-interview', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question: currentQuestion,
        ai_answer: currentAnswer,
        speech_analysis: scores,
        llm_generation: currentGeneration || {},
        notes: notes,
        duration: scores.durSec || 0
      })
    });
    const data = await res.json();
    
    if (!data.success) throw new Error(data.error || 'Save failed');

    showToast('✅ Interview saved!', 'success', 2000);
    btn.textContent = '✅ Saved!';
    
    // Move to next question after manual save too
    setTimeout(() => {
      moveToNextQuestion();
    }, 2000);
    
  } catch (e) {
    showToast('❌ Save failed: ' + e.message, 'error', 4000);
    btn.textContent = '💾 Save Interview';
    btn.disabled = false;
  }
}

// ─────────────────────────────────────────────────────────────
// RESET / NEW QUESTION
// ─────────────────────────────────────────────────────────────
function newQuestion() {
  clearAutoAnswerTimers();
  clearAutoNextQuestionTimer();
  clearPendingQuestionGeneration();
  clearPreparedAnswerState();
  generationSessionId++;
  if (questionRecog) {
    questionRecog.cleanStop();
  }

  currentState    = STATE.IDLE;
  currentQuestion = '';
  currentAnswer   = '';
  currentGeneration = null;
  manuallyStopping = false;
  practicePlaybackStarted = false;
  syncWakeLock(); syncUI();

  cancelAnimationFrame(scrollRAF);
  clearInterval(scrollInterval);  // Added this line
  scrollInterval = null;
  stopAnswerRecognition();

  $('final-text').textContent   = '';
  $('interim-text').textContent = '';
  $('question-controls').classList.add('hidden');
  $('transcript-placeholder').classList.remove('hidden');
  $('transcript-box').classList.add('hidden');
  togglePracticeQuestion(false);

  $('btn-record').classList.remove('recording');
  $('mic-hint').textContent = 'Tap to start listening';
  $('mic-hint').classList.remove('recording');
  updateGenerationMetrics(null);

  // Always reset the generate button — it may have been left disabled/renamed
  // from a previous interview's generateAndPractice() call
  const genBtn = $('btn-generate');
  if (genBtn) {
    genBtn.disabled    = false;
    genBtn.textContent = 'Generate Answer →';
  }

  updateStepProgress(1);
  showView('view-record');
}

// ─────────────────────────────────────────────────────────────
// TOAST
// ─────────────────────────────────────────────────────────────
let toastTimer = null;
function showToast(msg, type = '', duration = 3000) {
  const t = $('toast');
  t.textContent = msg;
  t.className   = 'show' + (type ? ' ' + type : '');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { t.classList.remove('show'); }, duration);
}

// ─────────────────────────────────────────────────────────────
// HISTORY PAGE — delete
// ─────────────────────────────────────────────────────────────
function toggleCard(id) {
  const card = document.querySelector(`.interview-card[data-id="${id}"]`);
  if (card) card.classList.toggle('expanded');
}

async function deleteInterview(id) {
  if (!confirm('Delete this interview record?')) return;
  try {
    const res = await fetch(`/api/delete-interview/${id}`, { method: 'DELETE' });
    const data = await res.json();
    if (data.success) {
      const card = document.querySelector(`.interview-card[data-id="${id}"]`);
      if (card) {
        card.style.opacity = '0';
        card.style.transform = 'translateX(-10px)';
        card.style.transition = 'all 0.3s ease';
        setTimeout(() => card.remove(), 300);
      }
      if (document.querySelectorAll('.interview-card').length === 0) {
        const list = $('interviews-list');
        if (list) list.innerHTML = '<div class="empty-state"><div class="big">📂</div><p>No interviews saved yet.</p></div>';
      }
    } else {
      showToast('Delete failed: ' + (data.error || ''), 'error');
    }
  } catch (e) {
    showToast('Delete failed: ' + e.message, 'error');
  }
}

// ─────────────────────────────────────────────────────────────
// INIT
// ─────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  if (!SpeechRecognition) {
    const warn = document.createElement('div');
    warn.style.cssText = 'background:#fb7185;color:#000;padding:10px 16px;text-align:center;font-size:14px;font-weight:600;';
    warn.textContent = '⚠️ Speech recognition requires Chrome or Edge browser.';
    document.body.prepend(warn);
  }

  // Load settings first (applies text size, scroll speed, etc.)
  loadSettings();
  loadLLMConfig();  // fetch active provider/model from server

  // Run LLM health check immediately, then every 5 minutes
  runLLMHealthCheck();
  setInterval(runLLMHealthCheck, 5 * 60 * 1000);

  // Sync all scroll speed sliders on page
  document.querySelectorAll('.scroll-speed-input').forEach(slider => {
    const labels = { 1:'Very Slow', 2:'Slow', 3:'Normal', 4:'Fast', 5:'Very Fast' };
    slider.value = appSettings.scrollSpeed;
    slider.addEventListener('input', () => {
      appSettings.scrollSpeed = parseInt(slider.value);
      document.querySelectorAll('.scroll-speed-input').forEach(s => s.value = slider.value);
      const lbl = $('scroll-speed-label');
      if (lbl) lbl.textContent = labels[slider.value] || 'Normal';
    });
  });

  // ── Pre-warm everything so STT is instant when interview starts ──
  // 1. Request mic permission early so the browser doesn't show a permission
  //    dialog mid-sentence, which would drop the first few words.
  if (navigator.mediaDevices?.getUserMedia) {
    navigator.mediaDevices.getUserMedia({ audio: true })
      .then(stream => {
        micWarmupAttempted = true;
        // Keep the stream alive for 300 ms then stop — this primes the mic
        // driver so subsequent getUserMedia calls return instantly.
        setTimeout(() => stream.getTracks().forEach(t => t.stop()), 300);
      })
      .catch(err => console.warn('Mic pre-warm failed:', err?.name || err));
  }

  // 2. Pre-create the question recognizer so Chrome's STT engine connects
  //    to Google's servers before the user taps the mic button.
  //    This eliminates the 300-800 ms cold-start delay.
  if (SpeechRecognition) {
    setTimeout(() => {
      if (ensureQuestionRecognizerReady()) {
        console.log('Question recognizer pre-initialized');
      }
    }, 500); // Slight delay to not compete with page render
  }

  updateStepProgress(1);
  showView('view-record');
});

document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'visible') {
    syncWakeLock(); syncUI();
  } else if (wakeLockSentinel) {
    releaseWakeLock();
  }
});

window.addEventListener('beforeunload', () => {
  releaseWakeLock();
});
