'use strict';
/* ═══════════════════════════════════════════════════════════
   PhishGuard — Real-Time Frontend
   WebSocket + REST + Chart.js visualizations
   ═══════════════════════════════════════════════════════════ */

// ── State ────────────────────────────────────────────────────
let socket       = null;
let feedItems    = [];
let selectedId   = null;
let gaugeChart   = null;
let imapRunning  = false;
let folderRunning = false;
let currentFolder = null;
let scanInProgress = false;
let modelMetrics = null;

// ── Colour helpers ───────────────────────────────────────────
const COLORS = {
  PHISHING:   '#ef4444',
  SUSPICIOUS: '#f59e0b',
  SAFE:       '#22c55e',
};
function verdictClass(v) {
  return v === 'PHISHING' ? 'phishing' : v === 'SUSPICIOUS' ? 'suspicious' : 'safe';
}
function verdictBadgeClass(v) {
  return `verdict-badge verdict-${verdictClass(v)}`;
}

// ── Socket.IO ────────────────────────────────────────────────
function connectSocket() {
  socket = io({ transports: ['websocket', 'polling'] });

  socket.on('connect', () => {
    console.log('Socket connected');
    document.getElementById('liveIndicator').style.opacity = '1';
  });

  socket.on('disconnect', () => {
    document.getElementById('liveIndicator').style.opacity = '0.4';
  });

  socket.on('model_status', data => {
    const dot   = document.getElementById('modelDot');
    const label = document.getElementById('modelLabel');
    const acc   = document.getElementById('statAccuracy');
    if (data.loaded) {
      dot.classList.add('active');
      dot.classList.remove('error');
      modelMetrics = data.metrics || {};
      label.textContent = `Model: ${(modelMetrics.accuracy * 100 || 0).toFixed(1)}% acc`;
      acc.textContent   = `${(modelMetrics.accuracy * 100 || 0).toFixed(1)}%`;
    } else {
      dot.classList.remove('active');
      dot.classList.add('error');
      label.textContent = 'Model not trained — run setup.py';
      acc.textContent   = '—';
      modelMetrics = null;
      showToast('warn', 'Model Not Loaded',
        'Run python setup.py to download data & train. App works in heuristic-only mode.', 8000);
    }
  });

  socket.on('stats_update', data => {
    updateStats(data);
  });

  socket.on('history', items => {
    items.forEach(r => addToFeed(r, false));
  });

  socket.on('new_scan', result => {
    addToFeed(result, true);
    if (result.verdict === 'PHISHING') {
      showToast('danger',
        '🚨 Phishing Detected!',
        `${result.subject.slice(0, 50)}  —  Risk: ${result.final_score}%`);
    } else if (result.verdict === 'SUSPICIOUS') {
      showToast('warn',
        '⚠ Suspicious Email',
        `${result.subject.slice(0, 50)}  —  Risk: ${result.final_score}%`);
    }
  });

  socket.on('scan_result', result => {
    setScanLoading(false);
    showDetail(result);
  });

  socket.on('scan_error', data => {
    setScanLoading(false);
    showToast('warn', 'Scan Error', data.message);
  });
}

// ── Stats ─────────────────────────────────────────────────────
function updateStats(data) {
  animateNumber('statTotal',      data.total_scanned   || 0);
  animateNumber('statPhishing',   data.phishing_found  || 0);
  animateNumber('statSuspicious', data.suspicious_found|| 0);
  animateNumber('statSafe',       data.safe_found      || 0);
}

function animateNumber(id, target) {
  const el  = document.getElementById(id);
  const cur = parseInt(el.textContent) || 0;
  if (cur === target) return;
  const step = Math.ceil(Math.abs(target - cur) / 12);
  let val = cur;
  const iv = setInterval(() => {
    val = val < target ? Math.min(val + step, target) : Math.max(val - step, target);
    el.textContent = val;
    if (val === target) clearInterval(iv);
  }, 30);
}

// ── Feed ──────────────────────────────────────────────────────
function addToFeed(result, isNew) {
  // Remove duplicate
  feedItems = feedItems.filter(r => r.id !== result.id);
  if (isNew) feedItems.unshift(result);
  else       feedItems.push(result);

  document.getElementById('feedEmpty').style.display = 'none';
  renderFeed();
}

function renderFeed() {
  const filterVal = document.getElementById('filterVerdict').value;
  const list      = document.getElementById('feedList');
  const items     = filterVal === 'all' ? feedItems : feedItems.filter(r => r.verdict === filterVal);

  // Keep existing DOM nodes for non-new items; rebuild when count changes
  const existing = list.querySelectorAll('.feed-item');
  if (existing.length !== items.length) {
    // Full rebuild
    list.innerHTML = '';
    if (feedItems.length === 0) {
      document.getElementById('feedEmpty').style.display = 'flex';
    }
    items.forEach((r, i) => {
      const el = buildFeedItem(r, i === 0);
      list.appendChild(el);
    });
  }
}

function buildFeedItem(r, isNew) {
  const el  = document.createElement('div');
  const vc  = verdictClass(r.verdict);
  el.className = `feed-item ${vc}${isNew ? ' new-alert' : ''}`;
  el.dataset.id = r.id;
  el.onclick = () => showDetail(r);

  const color = COLORS[r.verdict];
  const time  = new Date(r.timestamp).toLocaleTimeString();

  el.innerHTML = `
    <div class="feed-item-header">
      <span class="${verdictBadgeClass(r.verdict)}">${r.verdict}</span>
      <span class="feed-subject">${escHtml(r.subject)}</span>
      <span class="feed-score" style="color:${color}">${r.final_score}%</span>
    </div>
    <div class="feed-from">From: ${escHtml(r.from)}</div>
    <div class="mini-bar">
      <div class="mini-bar-fill" style="width:${r.final_score}%;background:${color}"></div>
    </div>
    <div class="feed-bottom">
      <span class="feed-time">${time}</span>
      <span class="feed-source">${escHtml(r.source || 'manual')}</span>
    </div>
  `;
  return el;
}

function filterFeed() { renderFeed(); }

function clearFeed() {
  feedItems = [];
  document.getElementById('feedList').innerHTML = '';
  document.getElementById('feedEmpty').style.display = 'flex';
  document.getElementById('detailPlaceholder').style.display = 'flex';
  document.getElementById('detailContent').style.display = 'none';
}

// ── Detail Panel ──────────────────────────────────────────────
function showDetail(r) {
  selectedId = r.id;
  document.getElementById('detailPlaceholder').style.display = 'none';
  const dc = document.getElementById('detailContent');
  dc.style.display = 'block';
  dc.innerHTML = buildDetailHTML(r);

  // Draw gauge
  drawGauge(r.final_score, COLORS[r.verdict]);

  // Highlight selected feed item
  document.querySelectorAll('.feed-item').forEach(el => {
    el.style.background = el.dataset.id === r.id ? 'var(--surface3)' : '';
  });
}

function buildDetailHTML(r) {
  const color = COLORS[r.verdict];
  const vc    = verdictClass(r.verdict);

  let urlsHtml = '';
  if (r.urls && r.urls.length) {
    urlsHtml = r.urls.map(u => {
      const flagsHtml = u.flags.map(f => `<span class="url-flag">${escHtml(f)}</span>`).join('');
      const fillColor = u.risk >= 70 ? 'var(--danger)' : u.risk >= 40 ? 'var(--warn)' : 'var(--safe)';
      return `
        <div class="url-item">
          <div class="url-text">${escHtml(u.url)}</div>
          ${flagsHtml ? `<div class="url-flags">${flagsHtml}</div>` : ''}
          <div class="url-risk-bar"><div class="url-risk-fill" style="width:${u.risk}%;background:${fillColor}"></div></div>
        </div>
      `;
    }).join('');
  } else {
    urlsHtml = '<span style="font-size:0.78rem;color:var(--text3)">No URLs detected</span>';
  }

  let headerIssuesHtml = '';
  if (r.header_issues && r.header_issues.length) {
    headerIssuesHtml = r.header_issues.map(i => `
      <div class="header-issue">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
        ${escHtml(i)}
      </div>
    `).join('');
  } else {
    headerIssuesHtml = '<div class="header-ok">No header anomalies detected.</div>';
  }

  function tagsHtml(arr, cls='') {
    return arr && arr.length
      ? arr.map(t => `<span class="tag ${cls}">${escHtml(t)}</span>`).join('')
      : '<span style="font-size:0.75rem;color:var(--text3)">None detected</span>';
  }

  const ind = r.indicators || {};

  return `
    <div class="detail-verdict-bar">
      <div class="gauge-container">
        <canvas id="gaugeCanvas" width="160" height="90"></canvas>
        <div class="gauge-score" style="color:${color}">${r.final_score}</div>
      </div>
      <div class="gauge-label">Risk Score</div>
      <div class="verdict-big" style="color:${color}">${r.verdict}</div>
      <span class="risk-level-badge" style="background:${color}22;color:${color}">${r.risk_level} RISK</span>
    </div>

    <div class="detail-section">
      <div class="detail-section-title">Score Breakdown</div>
      <div class="score-bars">
        <div class="score-row">
          <div class="score-header"><span>ML Model Score</span><span style="color:${COLORS[r.verdict]}">${r.ml_score}%</span></div>
          <div class="score-bar"><div class="score-bar-fill" style="width:${r.ml_score}%;background:${color}"></div></div>
        </div>
        <div class="score-row">
          <div class="score-header"><span>Heuristic Score</span><span style="color:${COLORS[r.verdict]}">${r.heuristic_score}%</span></div>
          <div class="score-bar"><div class="score-bar-fill" style="width:${r.heuristic_score}%;background:var(--cyan)"></div></div>
        </div>
      </div>
    </div>

    <div class="detail-section">
      <div class="detail-section-title">Email Info</div>
      <div class="meta-grid">
        <div class="meta-item"><div class="meta-key">From</div><div class="meta-val">${escHtml(r.from)}</div></div>
        <div class="meta-item"><div class="meta-key">Subject</div><div class="meta-val">${escHtml(r.subject)}</div></div>
        ${r.header_info ? `
        <div class="meta-item"><div class="meta-key">DKIM</div><div class="meta-val" style="color:${r.header_info.has_dkim ? 'var(--safe)' : 'var(--danger)'}">${r.header_info.has_dkim ? 'Present' : 'Missing'}</div></div>
        <div class="meta-item"><div class="meta-key">Hop Count</div><div class="meta-val">${r.header_info.hop_count || 0}</div></div>
        ` : ''}
      </div>
      ${r.body_preview ? `<div style="margin-top:10px;font-size:0.73rem;color:var(--text3);line-height:1.5;border:1px solid var(--border);border-radius:var(--radius-sm);padding:8px 10px;background:var(--surface2)">${escHtml(r.body_preview)}</div>` : ''}
    </div>

    <div class="detail-section">
      <div class="detail-section-title">URLs (${(r.urls||[]).length})</div>
      <div class="url-list">${urlsHtml}</div>
    </div>

    <div class="detail-section">
      <div class="detail-section-title">Header Analysis</div>
      <div class="header-issues">${headerIssuesHtml}</div>
    </div>

    <div class="detail-section">
      <div class="detail-section-title">Threat Indicators</div>
      <div style="display:flex;flex-direction:column;gap:10px">
        <div>
          <div style="font-size:0.72rem;color:var(--text3);margin-bottom:5px">Urgency / Pressure</div>
          <div class="indicator-tags">${tagsHtml(ind.urgency, 'tag-warn')}</div>
        </div>
        <div>
          <div style="font-size:0.72rem;color:var(--text3);margin-bottom:5px">Credential Requests</div>
          <div class="indicator-tags">${tagsHtml(ind.credentials, 'tag-danger')}</div>
        </div>
        <div>
          <div style="font-size:0.72rem;color:var(--text3);margin-bottom:5px">Threats / Warnings</div>
          <div class="indicator-tags">${tagsHtml(ind.threats, 'tag-danger')}</div>
        </div>
        <div>
          <div style="font-size:0.72rem;color:var(--text3);margin-bottom:5px">Reward / Bait</div>
          <div class="indicator-tags">${tagsHtml(ind.rewards, 'tag-warn')}</div>
        </div>
      </div>
    </div>

    ${r.heuristic_factors && r.heuristic_factors.length ? `
    <div class="detail-section">
      <div class="detail-section-title">Detection Reasons</div>
      <div class="header-issues">
        ${r.heuristic_factors.map(f => `
          <div class="header-issue">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>
            ${escHtml(f)}
          </div>
        `).join('')}
      </div>
    </div>
    ` : ''}
  `;
}

// ── Gauge Chart ───────────────────────────────────────────────
function drawGauge(score, color) {
  const canvas = document.getElementById('gaugeCanvas');
  if (!canvas) return;
  if (gaugeChart) { gaugeChart.destroy(); gaugeChart = null; }

  const pct  = score / 100;
  const rest = 1 - pct;

  gaugeChart = new Chart(canvas, {
    type: 'doughnut',
    data: {
      datasets: [{
        data: [pct, rest],
        backgroundColor: [color, 'rgba(255,255,255,0.05)'],
        borderColor: 'transparent',
        borderWidth: 0,
        hoverBorderWidth: 0,
      }]
    },
    options: {
      circumference: 180,
      rotation: -90,
      cutout: '78%',
      animation: { duration: 700, easing: 'easeOutQuart' },
      plugins: { legend: { display: false }, tooltip: { enabled: false } },
      events: [],
    }
  });
}

// ── Scan email ────────────────────────────────────────────────
function scanEmail() {
  const raw = document.getElementById('emailInput').value.trim();
  if (!raw) {
    showToast('warn', 'No Input', 'Please paste email content first.');
    return;
  }
  setScanLoading(true);
  socket.emit('scan_email', { raw_email: raw });
}

function setScanLoading(loading) {
  const btn = document.getElementById('scanBtn');
  const ta  = document.getElementById('emailInput');
  if (loading) {
    btn.innerHTML = `<div class="spinner"></div> Analyzing…`;
    btn.disabled = true;
    ta.classList.add('scanning');
    scanInProgress = true;
  } else {
    btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg> Analyze Email`;
    btn.disabled = false;
    ta.classList.remove('scanning');
    scanInProgress = false;
  }
}

// Keyboard shortcut: Ctrl+Enter to scan
document.addEventListener('keydown', e => {
  if (e.ctrlKey && e.key === 'Enter' && !scanInProgress) scanEmail();
});

// ── IMAP ──────────────────────────────────────────────────────
function onProviderChange() {
  const p = document.getElementById('imapProvider').value;
  document.getElementById('customHostRow').style.display = p === 'custom' ? 'block' : 'none';
}

async function startImap() {
  const provider = document.getElementById('imapProvider').value;
  const host     = document.getElementById('imapHost').value.trim();
  const username = document.getElementById('imapUser').value.trim();
  const password = document.getElementById('imapPass').value;
  const folder   = document.getElementById('imapFolder').value.trim() || 'INBOX';

  if (!username || !password) {
    showToast('warn', 'Missing Credentials', 'Enter your email and password.'); return;
  }

  const btn = document.getElementById('imapStartBtn');
  btn.innerHTML = `<div class="spinner"></div> Connecting…`;
  btn.disabled  = true;

  const body = { provider, username, password, folder };
  if (provider === 'custom') body.host = host;

  try {
    const r    = await fetch('/api/monitor/imap/start', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    const data = await r.json();
    if (data.ok) {
      imapRunning = true;
      document.getElementById('imapStatus').classList.add('active');
      document.getElementById('imapStopBtn').disabled = false;
      showToast('info', 'IMAP Connected', data.message);
    } else {
      showToast('danger', 'IMAP Failed', data.message);
    }
  } catch (e) {
    showToast('danger', 'Connection Error', e.message);
  } finally {
    btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg> Connect`;
    btn.disabled  = false;
  }
}

async function stopImap() {
  try {
    const r = await fetch('/api/monitor/imap/stop', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
    const d = await r.json();
    imapRunning = false;
    document.getElementById('imapStatus').classList.remove('active');
    document.getElementById('imapStopBtn').disabled = true;
    showToast('info', 'IMAP Stopped', d.message);
  } catch (e) {
    showToast('danger', 'Error', e.message);
  }
}

// ── Folder ────────────────────────────────────────────────────
async function startFolder() {
  const path = document.getElementById('folderPath').value.trim();
  if (!path) { showToast('warn', 'No Folder', 'Enter a folder path.'); return; }

  const btn = document.getElementById('folderStartBtn');
  btn.innerHTML = `<div class="spinner"></div> Starting…`;
  btn.disabled  = true;

  try {
    const r = await fetch('/api/monitor/folder/start', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ folder_path: path }),
    });
    const d = await r.json();
    if (d.ok) {
      folderRunning = true;
      currentFolder = path;
      document.getElementById('folderStatus').classList.add('active');
      document.getElementById('folderStopBtn').disabled = false;
      showToast('info', 'Watching Folder', d.message);
    } else {
      showToast('danger', 'Folder Error', d.message);
    }
  } catch (e) {
    showToast('danger', 'Error', e.message);
  } finally {
    btn.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="5 3 19 12 5 21 5 3"/></svg> Watch`;
    btn.disabled  = false;
  }
}

async function stopFolder() {
  if (!currentFolder) return;
  try {
    const r = await fetch('/api/monitor/folder/stop', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ folder_path: currentFolder }),
    });
    const d = await r.json();
    folderRunning = false;
    document.getElementById('folderStatus').classList.remove('active');
    document.getElementById('folderStopBtn').disabled = true;
    showToast('info', 'Stopped', d.message);
    currentFolder = null;
  } catch (e) {
    showToast('danger', 'Error', e.message);
  }
}

// ── Toast ─────────────────────────────────────────────────────
function showToast(type, title, message, duration = 5000) {
  const icons = {
    danger: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 001.71 3h16.94a2 2 0 001.71-3L13.71 3.86a2 2 0 00-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>`,
    warn:   `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>`,
    safe:   `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 11-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>`,
    info:   `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>`,
  };
  const toast = document.createElement('div');
  toast.className = `alert-toast ${type}`;
  toast.innerHTML = `
    <div class="toast-icon toast-${type}-icon">${icons[type] || icons.info}</div>
    <div><div class="toast-title">${escHtml(title)}</div><div class="toast-message">${escHtml(message)}</div></div>
  `;
  document.getElementById('alertContainer').appendChild(toast);
  setTimeout(() => toast.style.opacity = '0', duration - 300);
  setTimeout(() => toast.remove(), duration);
}

// ── Modal ─────────────────────────────────────────────────────
function openModal(html) {
  document.getElementById('modalContent').innerHTML = html;
  document.getElementById('modalOverlay').classList.add('open');
}
function closeModal() {
  document.getElementById('modalOverlay').classList.remove('open');
}

// ── Model Performance Modal ──────────────────────────────────
function showModelPerformance() {
  if (!modelMetrics) {
    showToast('warn', 'Model Metrics Not Loaded', 'Please wait for the model to load or run setup.py/train_model.py.');
    return;
  }

  const m = modelMetrics;
  const cm = m.cm || [[0, 0], [0, 0]];
  
  // Calculate totals
  const totalSafe = cm[0][0] + cm[0][1];
  const totalPhish = cm[1][0] + cm[1][1];

  const tnPct = totalSafe > 0 ? ((cm[0][0] / totalSafe) * 100).toFixed(1) : '0.0';
  const fpPct = totalSafe > 0 ? ((cm[0][1] / totalSafe) * 100).toFixed(1) : '0.0';
  const fnPct = totalPhish > 0 ? ((cm[1][0] / totalPhish) * 100).toFixed(1) : '0.0';
  const tpPct = totalPhish > 0 ? ((cm[1][1] / totalPhish) * 100).toFixed(1) : '0.0';

  const html = `
    <div class="model-perf-modal">
      <h2 style="margin-bottom:12px;font-weight:800;letter-spacing:-0.02em;background:linear-gradient(135deg, var(--purple), var(--cyan));-webkit-background-clip:text;-webkit-text-fill-color:transparent;display:flex;align-items:center;gap:10px;">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" style="width:24px;height:24px;color:var(--cyan);"><rect x="2" y="3" width="20" height="14" rx="2"/><line x1="8" y1="21" x2="16" y2="21"/><line x1="12" y1="17" x2="12" y2="21"/></svg>
        Model Performance Dashboard
      </h2>
      <p style="font-size:0.78rem;color:var(--text2);margin-bottom:20px;line-height:1.5;">
        Our Phishing Detector uses a Scikit-Learn ensemble Random Forest model, blending textual TF-IDF embeddings with 20 engineered features like suspicious TLDs, time-pressure patterns, exclamation counts, and credential-seeking keywords.
      </p>
      
      <div class="perf-stats-grid" style="display:grid;grid-template-columns:repeat(3, 1fr);gap:12px;margin-bottom:24px;">
        <div class="perf-stat-box" style="background:var(--surface2);border:1px solid var(--border);border-radius:var(--radius);padding:14px;text-align:center;box-shadow:inset 0 1px 0 rgba(255,255,255,0.03);">
          <div style="font-size:1.6rem;font-weight:800;color:var(--cyan);">${(m.accuracy * 100 || 0).toFixed(1)}%</div>
          <div style="font-size:0.68rem;color:var(--text2);text-transform:uppercase;letter-spacing:0.05em;margin-top:4px;font-weight:600;">Accuracy</div>
        </div>
        <div class="perf-stat-box" style="background:var(--surface2);border:1px solid var(--border);border-radius:var(--radius);padding:14px;text-align:center;box-shadow:inset 0 1px 0 rgba(255,255,255,0.03);">
          <div style="font-size:1.6rem;font-weight:800;color:var(--purple);">${(m.f1 * 100 || 0).toFixed(1)}%</div>
          <div style="font-size:0.68rem;color:var(--text2);text-transform:uppercase;letter-spacing:0.05em;margin-top:4px;font-weight:600;">F1-Score</div>
        </div>
        <div class="perf-stat-box" style="background:var(--surface2);border:1px solid var(--border);border-radius:var(--radius);padding:14px;text-align:center;box-shadow:inset 0 1px 0 rgba(255,255,255,0.03);">
          <div style="font-size:1.6rem;font-weight:800;color:var(--safe);">${(m.auc * 100 || 0).toFixed(1)}%</div>
          <div style="font-size:0.68rem;color:var(--text2);text-transform:uppercase;letter-spacing:0.05em;margin-top:4px;font-weight:600;">AUC-ROC</div>
        </div>
      </div>

      <div style="background:var(--surface2);border:1px solid var(--border);border-radius:var(--radius);padding:18px;margin-bottom:20px;box-shadow:inset 0 1px 0 rgba(255,255,255,0.03);">
        <h3 style="font-size:0.8rem;font-weight:700;color:var(--text);margin-bottom:14px;text-transform:uppercase;letter-spacing:0.05em;display:flex;align-items:center;gap:6px;">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" style="width:14px;height:14px;color:var(--purple);"><path d="M4 4h16v16H4z"/><path d="M9 9h6M9 12h6M9 15h4"/></svg>
          Confusion Matrix
        </h3>
        <div class="cm-grid" style="display:grid;grid-template-columns:90px 1fr 1fr;grid-template-rows:auto 100px 100px;gap:10px;align-items:center;text-align:center;">
          <!-- Headers -->
          <div></div>
          <div style="font-size:0.72rem;font-weight:700;color:var(--text2);text-transform:uppercase;letter-spacing:0.05em;">Predicted Safe</div>
          <div style="font-size:0.72rem;font-weight:700;color:var(--text2);text-transform:uppercase;letter-spacing:0.05em;">Predicted Phish</div>

          <!-- Actual Safe -->
          <div style="font-size:0.72rem;font-weight:700;color:var(--text2);text-align:right;padding-right:10px;text-transform:uppercase;letter-spacing:0.05em;line-height:1.2;">Actual<br>Safe</div>
          <div class="cm-cell tn" style="background:var(--safe-bg);border:1px solid rgba(34,197,94,0.15);border-radius:var(--radius-sm);height:100%;display:flex;flex-direction:column;justify-content:center;transition:transform 0.2s;cursor:help;" title="Correctly identified safe emails">
            <div style="font-size:1.4rem;font-weight:800;color:var(--safe);">${cm[0][0]}</div>
            <div style="font-size:0.65rem;color:var(--text2);margin-top:2px;">True Negatives</div>
            <div style="font-size:0.65rem;color:var(--text3);margin-top:1px;">${tnPct}% of safe</div>
          </div>
          <div class="cm-cell fp" style="background:var(--danger-bg);border:1px solid rgba(239,68,68,0.15);border-radius:var(--radius-sm);height:100%;display:flex;flex-direction:column;justify-content:center;transition:transform 0.2s;cursor:help;" title="Safe emails incorrectly classified as phishing">
            <div style="font-size:1.4rem;font-weight:800;color:var(--danger);">${cm[0][1]}</div>
            <div style="font-size:0.65rem;color:var(--text2);margin-top:2px;">False Positives</div>
            <div style="font-size:0.65rem;color:var(--text3);margin-top:1px;">${fpPct}% of safe</div>
          </div>

          <!-- Actual Phishing -->
          <div style="font-size:0.72rem;font-weight:700;color:var(--text2);text-align:right;padding-right:10px;text-transform:uppercase;letter-spacing:0.05em;line-height:1.2;">Actual<br>Phish</div>
          <div class="cm-cell fn" style="background:var(--danger-bg);border:1px solid rgba(239,68,68,0.15);border-radius:var(--radius-sm);height:100%;display:flex;flex-direction:column;justify-content:center;transition:transform 0.2s;cursor:help;" title="Phishing emails incorrectly classified as safe">
            <div style="font-size:1.4rem;font-weight:800;color:var(--danger);">${cm[1][0]}</div>
            <div style="font-size:0.65rem;color:var(--text2);margin-top:2px;">False Negatives</div>
            <div style="font-size:0.65rem;color:var(--text3);margin-top:1px;">${fnPct}% of phish</div>
          </div>
          <div class="cm-cell tp" style="background:var(--safe-bg);border:1px solid rgba(34,197,94,0.15);border-radius:var(--radius-sm);height:100%;display:flex;flex-direction:column;justify-content:center;transition:transform 0.2s;cursor:help;" title="Correctly identified phishing emails">
            <div style="font-size:1.4rem;font-weight:800;color:var(--safe);">${cm[1][1]}</div>
            <div style="font-size:0.65rem;color:var(--text2);margin-top:2px;">True Positives</div>
            <div style="font-size:0.65rem;color:var(--text3);margin-top:1px;">${tpPct}% of phish</div>
          </div>
        </div>
      </div>

      <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.75rem;color:var(--text2);">
        <div>Dataset: <strong style="color:var(--text);">${m.train_size || 0}</strong> train / <strong style="color:var(--text);">${m.test_size || 0}</strong> test split</div>
        <div style="font-style:italic;color:var(--text3);">Metrics updated upon last train/evaluation cycle.</div>
      </div>
    </div>
  `;
  openModal(html);
}

// ── Utils ─────────────────────────────────────────────────────
function escHtml(str) {
  return String(str || '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;')
    .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

// ── Boot ──────────────────────────────────────────────────────
window.addEventListener('DOMContentLoaded', () => {
  connectSocket();

  // Setup click triggers for the model performance dashboard
  const modelStatCard = document.getElementById('stat-model');
  if (modelStatCard) {
    modelStatCard.style.cursor = 'pointer';
    modelStatCard.addEventListener('click', showModelPerformance);
  }

  const modelBadge = document.getElementById('modelBadge');
  if (modelBadge) {
    modelBadge.style.cursor = 'pointer';
    modelBadge.addEventListener('click', showModelPerformance);
  }
});
