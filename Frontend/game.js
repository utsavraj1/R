/* ═══════════════════════════════════════════════
   Banking Focus Challenge — game.js
   YOLOv8 player-lock aware frontend logic
═══════════════════════════════════════════════ */

// ── Aspiration target data ────────────────────
const ASPIRATIONS = [
  {
    id: 0, icon: '🏠', title: 'Dream Home', subtitle: 'Own Your Space',
    stats: [
      { value: 'High', label: 'Priority' },
      { value: '5-15 Yrs', label: 'Horizon' },
      { value: 'Stability', label: 'Focus' }
    ],
    desc: 'Dream Home represents the aspiration of owning a comfortable home through disciplined planning, smart financing choices, and consistent financial habits.',
    features: ['Down Payment Plan', 'EMI Readiness', 'Credit Discipline', 'Milestone Tracking', 'Long-Term Stability']
  },
  {
    id: 1, icon: '🛡️', title: 'Secure Future', subtitle: 'Protect What Matters',
    stats: [
      { value: 'Critical', label: 'Priority' },
      { value: 'Long Term', label: 'Horizon' },
      { value: 'Safety', label: 'Focus' }
    ],
    desc: 'Secure Future captures the goal of building financial protection for family and life events using emergency savings, insurance cover, and retirement planning.',
    features: ['Emergency Corpus', 'Insurance Cover', 'Retirement Plan', 'Risk Management', 'Family Protection']
  },
  {
    id: 2, icon: '💼', title: 'Business Growth', subtitle: 'Scale With Confidence',
    stats: [
      { value: 'High', label: 'Priority' },
      { value: '3-7 Yrs', label: 'Horizon' },
      { value: 'Expansion', label: 'Focus' }
    ],
    desc: 'Business Growth highlights the aspiration to expand operations, improve cash flow, and invest in opportunities that move a business to its next stage.',
    features: ['Working Capital', 'Expansion Funding', 'Cash-Flow Planning', 'Reinvestment', 'Growth Metrics']
  },
  {
    id: 3, icon: '🏦', title: 'Premium Banking', subtitle: 'Elevated Experience',
    stats: [
      { value: 'Strategic', label: 'Priority' },
      { value: 'Ongoing', label: 'Horizon' },
      { value: 'Convenience', label: 'Focus' }
    ],
    desc: 'Premium Banking represents the aspiration for a seamless and exclusive banking relationship with tailored advisory, priority support, and curated services.',
    features: ['Priority Service', 'Wealth Advisory', 'Exclusive Offers', 'Global Access', 'Relationship Manager']
  }
];

// ── State ─────────────────────────────────────
const API_BASE = resolveApiBase();
const POLL_MS     = 100;
let   lastStage   = 'waiting';
let   score       = 0;
let   isAnimating = false;

function resolveApiBase() {
  const params = new URLSearchParams(window.location.search);
  const fromQuery = params.get('api');
  if (fromQuery) {
    try {
      const valid = new URL(fromQuery).origin;
      localStorage.setItem('bf_api_base', valid);
      return valid;
    } catch {
      // Ignore invalid query value and fallback.
    }
  }

  const stored = localStorage.getItem('bf_api_base');
  if (stored) return stored;

  return 'http://localhost:5000';
}

// ── DOM refs ──────────────────────────────────
const statusDot      = document.getElementById('statusDot');
const statusText     = document.getElementById('statusText');
const arrowEl        = document.getElementById('arrowEl');
const modalOverlay   = document.getElementById('modalOverlay');
const modalClose     = document.getElementById('modalClose');
const modalNext      = document.getElementById('modalNext');
const scoreValue     = document.getElementById('scoreValue');
const celebrationLayer = document.getElementById('celebrationLayer');
const dhanushOverlay = document.getElementById('dhanushOverlay');
const lockIndicator  = document.getElementById('lockIndicator');
const lockDot        = document.getElementById('lockDot');
const lockText       = document.getElementById('lockText');
const peopleCount    = document.getElementById('peopleCount');
const bowConfBar     = document.getElementById('bowConfBar');
const bowConfPct     = document.getElementById('bowConfPct');
const lockBadge      = document.getElementById('lockBadge');
const camFeed        = document.getElementById('camFeed');

if (camFeed) {
  camFeed.src = `${API_BASE}/video-feed`;
}

const guideSteps = {
  idle:    document.getElementById('gs-idle'),
  aim:     document.getElementById('gs-aim'),
  draw:    document.getElementById('gs-draw'),
  release: document.getElementById('gs-release')
};

// ── Status config ─────────────────────────────
const STAGE_CONFIG = {
  waiting: { dot: 'idle',    text: '🔍 Scanning for Dhanush…' },
  idle:    { dot: 'idle',    text: 'Waiting for gesture…' },
  aim:     { dot: 'aim',     text: '🎯 Aim detected — hold!' },
  draw:    { dot: 'draw',    text: '💪 Draw the bow…' },
  release: { dot: 'release', text: '🏹 Fire!' }
};

// ── Update header status ──────────────────────
function updateStatus(stage) {
  const cfg = STAGE_CONFIG[stage] || STAGE_CONFIG.idle;
  statusDot.className  = `status-dot ${cfg.dot}`;
  statusText.textContent = cfg.text;

  Object.entries(guideSteps).forEach(([key, el]) => {
    if (el) el.classList.toggle('active', key === stage);
  });
}

// ── Update lock indicator ─────────────────────
function updateLockUI(data) {
  const { player_locked, bow_detected, bow_confidence, player_count } = data;

  // Lock dot color + CSS state class on indicator pill
  const lockEl = document.getElementById('lockIndicator');
  if (player_locked) {
    lockDot.style.background = '#44e07a';
    lockDot.style.boxShadow  = '0 0 8px #44e07a';
    lockText.textContent     = 'Player Locked ✓';
    if (lockEl) { lockEl.classList.remove('scanning','detecting'); lockEl.classList.add('locked'); }
  } else if (bow_detected) {
    lockDot.style.background = '#F0B429';
    lockDot.style.boxShadow  = '0 0 8px #F0B429';
    lockText.textContent     = 'Bow Detected — Locking…';
    if (lockEl) { lockEl.classList.remove('scanning','locked'); lockEl.classList.add('detecting'); }
  } else {
    lockDot.style.background = '#e35b5b';
    lockDot.style.boxShadow  = '0 0 8px #e35b5b';
    lockText.textContent     = 'Scanning for Dhanush…';
    if (lockEl) { lockEl.classList.remove('locked','detecting'); lockEl.classList.add('scanning'); }
  }

  // People count
  if (peopleCount) peopleCount.textContent = player_count;

  // Bow confidence bar
  const pct = Math.round(bow_confidence * 100);
  if (bowConfBar) bowConfBar.style.width = `${pct}%`;
  if (bowConfPct) bowConfPct.textContent = `${pct}%`;

  // Lock badge pill
  if (lockBadge) {
    lockBadge.textContent = player_locked ? 'ON' : 'OFF';
    lockBadge.classList.toggle('on', player_locked);
  }

  // Full-screen overlay
  if (dhanushOverlay) {
    dhanushOverlay.classList.toggle('visible', !player_locked);
  }
}

// ── Card highlight ────────────────────────────
let lastTargeted = -1;
const CONFETTI_COLORS = ['#F0B429', '#E07B39', '#44e07a', '#4a9eff', '#fff0b3'];

function highlightCard(index) {
  if (lastTargeted !== -1 && lastTargeted !== index) {
    document.getElementById(`card-${lastTargeted}`)?.classList.remove('targeted');
  }
  if (index >= 0 && index <= 3) {
    document.getElementById(`card-${index}`)?.classList.add('targeted');
    lastTargeted = index;
  }
}

function clearTargeted() {
  document.querySelectorAll('.card.targeted').forEach(el => el.classList.remove('targeted'));
  lastTargeted = -1;
}

// ── Arrow animation ───────────────────────────
function fireArrow(cardIndex) {
  if (isAnimating) return;
  isAnimating = true;

  const card = document.getElementById(`card-${cardIndex}`);
  if (!card) { isAnimating = false; return; }

  const arena     = document.querySelector('.arena');
  const arenaRect = arena.getBoundingClientRect();
  const cardRect  = card.getBoundingClientRect();

  const targetX = cardRect.left - arenaRect.left + cardRect.width  / 2;
  const targetY = cardRect.top  - arenaRect.top  + cardRect.height / 2;
  const startX  = -80;
  const startY  = targetY;

  const dx    = targetX - startX;
  const dy    = targetY - startY;
  const angle = Math.atan2(dy, dx) * (180 / Math.PI);
  const dist  = Math.sqrt(dx * dx + dy * dy);
  const dur   = Math.max(0.4, Math.min(0.9, dist / 800));

  arrowEl.style.transition = 'none';
  arrowEl.style.opacity    = '1';
  arrowEl.style.left       = `${startX}px`;
  arrowEl.style.top        = `${startY - 8}px`;
  arrowEl.style.transform  = `rotate(${angle}deg)`;

  requestAnimationFrame(() => {
    arrowEl.style.transition = `left ${dur}s cubic-bezier(0.22,1,0.36,1), top ${dur}s cubic-bezier(0.22,1,0.36,1)`;
    arrowEl.style.left       = `${targetX - 40}px`;
    arrowEl.style.top        = `${targetY - 8}px`;
  });

  setTimeout(() => {
    arrowEl.style.opacity = '0';
    card.classList.add('hit');
    card.addEventListener('animationend', () => card.classList.remove('hit'), { once: true });
    clearTargeted();
    setTimeout(() => { showModal(cardIndex); isAnimating = false; }, 250);
  }, dur * 1000 + 50);
}

// ── Modal ─────────────────────────────────────
function showModal(cardIndex) {
  const aspiration = ASPIRATIONS[cardIndex];
  if (!aspiration) return;

  document.getElementById('modalIcon').textContent     = aspiration.icon;
  document.getElementById('modalTitle').textContent    = aspiration.title;
  document.getElementById('modalSubtitle').textContent = aspiration.subtitle;
  document.getElementById('modalDesc').textContent     = aspiration.desc;

  document.getElementById('modalStats').innerHTML = aspiration.stats.map(s => `
    <div class="stat-item">
      <div class="stat-item__value">${s.value}</div>
      <div class="stat-item__label">${s.label}</div>
    </div>`).join('');

  document.getElementById('modalFeatures').innerHTML = aspiration.features.map(f =>
    `<span class="feature-tag">${f}</span>`).join('');

  launchConfetti();
  modalOverlay.classList.add('open');

  score++;
  scoreValue.textContent = score;
  scoreValue.classList.add('bump');
  scoreValue.addEventListener('animationend', () => scoreValue.classList.remove('bump'), { once: true });
}

function launchConfetti() {
  if (!celebrationLayer) return;

  celebrationLayer.innerHTML = '';

  Array.from({ length: 24 }).forEach((_, index) => {
    const piece = document.createElement('span');
    const width = 8 + Math.random() * 8;
    const height = 14 + Math.random() * 12;
    piece.className = 'confetti';
    piece.style.left = `${Math.random() * 100}%`;
    piece.style.setProperty('--confetti-color', CONFETTI_COLORS[index % CONFETTI_COLORS.length]);
    piece.style.setProperty('--confetti-width', `${width}px`);
    piece.style.setProperty('--confetti-height', `${height}px`);
    piece.style.setProperty('--delay', `${Math.random() * 1.4}s`);
    piece.style.setProperty('--fall-duration', `${5.8 + Math.random() * 3.4}s`);
    piece.style.setProperty('--spin-duration', `${3.8 + Math.random() * 2.2}s`);
    piece.style.setProperty('--drift', `${-40 + Math.random() * 80}px`);
    piece.style.setProperty('--rotation', `${360 + Math.random() * 540}deg`);
    celebrationLayer.appendChild(piece);
  });
}

function closeModal() {
  modalOverlay.classList.remove('open');
  if (celebrationLayer) celebrationLayer.innerHTML = '';
}
modalClose.addEventListener('click', closeModal);
modalNext.addEventListener('click', closeModal);
modalOverlay.addEventListener('click', e => { if (e.target === modalOverlay) closeModal(); });

// ── Polling ───────────────────────────────────
async function pollGesture() {
  try {
    const res  = await fetch(`${API_BASE}/gesture-status`, { signal: AbortSignal.timeout(400) });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    const stage     = (data.stage || 'waiting').toLowerCase();
    const cardIndex = typeof data.card_index === 'number' ? data.card_index : -1;

    // Update all UI
    updateStatus(stage);
    updateLockUI(data);

    // Camera blink effect
    if (camFeed) {
      camFeed.classList.add('blink');
    }

    // Only interact if player is locked
    if (data.player_locked) {
      if ((stage === 'aim' || stage === 'draw') && cardIndex >= 0) {
        highlightCard(cardIndex);
      }
      if (stage === 'release' && lastStage !== 'release') {
        if (cardIndex >= 0 && !isAnimating && !modalOverlay.classList.contains('open')) {
          fireArrow(cardIndex);
        }
      }
      if (stage === 'idle') clearTargeted();
    } else {
      clearTargeted();
    }

    lastStage = stage;

  } catch {
    updateStatus('waiting');
    if (dhanushOverlay) dhanushOverlay.classList.add('visible');
    // Remove camera blink if offline
    if (camFeed) {
      camFeed.classList.remove('blink');
    }
  }
}

// ── Keyboard demo mode ────────────────────────
document.addEventListener('keydown', e => {
  const key = parseInt(e.key, 10);
  if (key >= 1 && key <= 4 && !isAnimating && !modalOverlay.classList.contains('open')) {
    const idx = key - 1;
    highlightCard(idx);
    updateStatus('draw');
    setTimeout(() => { updateStatus('release'); fireArrow(idx); }, 500);
  }
  if (e.key === 'Escape') closeModal();
});

// ── Start ─────────────────────────────────────
setInterval(pollGesture, POLL_MS);
pollGesture();

console.log('%c🏹 Banking Focus Challenge — YOLOv8 Ready', 'color:#F0B429;font-size:16px;font-weight:bold');
console.log('Press 1–4 to demo without backend');