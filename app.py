# -*- coding: utf-8 -*-
"""
app.py — Flask-SocketIO real-time phishing detection server.
Serves the dashboard and handles WebSocket events.
"""

import os
import sys
import json
import pickle
import logging
import threading
from datetime import datetime
from collections import deque

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from flask import Flask, render_template, request, jsonify
from flask_socketio import SocketIO, emit

from analyzer import analyze_email
from email_monitor import EmlFolderMonitor, ImapMonitor, IMAP_SERVERS

# ── App setup ───────────────────────────────────────────────

app     = Flask(__name__)
app.config["SECRET_KEY"] = "phishguard-secret-2024"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("app")

# ── Global state ────────────────────────────────────────────

model_bundle    = None
scan_history    = deque(maxlen=200)
folder_monitors = {}
imap_monitor    = None
stats           = {
    "total_scanned": 0,
    "phishing_found": 0,
    "suspicious_found": 0,
    "safe_found": 0,
    "started": datetime.now().isoformat(),
}
state_lock = threading.Lock()


# ── Load model ───────────────────────────────────────────────

def load_model():
    global model_bundle
    model_path = "model/phishing_model.pkl"
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            model_bundle = pickle.load(f)
        logger.info("Model loaded: model/phishing_model.pkl")
        return True
    logger.warning("Model not found. Run: python setup.py first.")
    return False


def get_model_metrics():
    metrics_path = "model/metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            return json.load(f)
    return {}


# ── Emit helper ──────────────────────────────────────────────

def emit_to_all(event: str, data: dict):
    """Thread-safe emit to all connected clients."""
    socketio.emit(event, data, namespace="/")


def process_and_emit(raw_email_text: str, source: str = "manual") -> dict:
    """Analyze an email and update stats, history, then emit."""
    global stats
    result = analyze_email(raw_email_text, model_bundle)
    result["source"] = source

    with state_lock:
        stats["total_scanned"] += 1
        if result["verdict"] == "PHISHING":
            stats["phishing_found"] += 1
        elif result["verdict"] == "SUSPICIOUS":
            stats["suspicious_found"] += 1
        else:
            stats["safe_found"] += 1
        scan_history.appendleft(result)

    emit_to_all("new_scan",    result)
    emit_to_all("stats_update", dict(stats))
    return result


# ── REST API ─────────────────────────────────────────────────

@app.route("/")
def index():
    metrics = get_model_metrics()
    return render_template("index.html",
                           model_loaded=model_bundle is not None,
                           metrics=metrics)


@app.route("/api/scan", methods=["POST"])
def api_scan():
    data = request.get_json(force=True)
    raw  = data.get("raw_email", "").strip()
    if not raw:
        return jsonify({"error": "No email content provided"}), 400
    result = process_and_emit(raw, source="manual-paste")
    return jsonify(result)


@app.route("/api/history")
def api_history():
    return jsonify(list(scan_history))


@app.route("/api/stats")
def api_stats():
    return jsonify(dict(stats))


@app.route("/api/monitor/folder/start", methods=["POST"])
def start_folder_monitor():
    data   = request.get_json(force=True)
    folder = data.get("folder_path", "").strip()
    if not folder or not os.path.isdir(folder):
        return jsonify({"ok": False, "message": f"Folder not found: {folder}"}), 400

    if folder in folder_monitors:
        folder_monitors[folder].stop()

    mon = EmlFolderMonitor(folder,
                           lambda raw: analyze_email(raw, model_bundle),
                           lambda ev, d: process_and_emit(d.get("raw",""), source=f"folder:{folder}"))

    # Override emit to work with raw result dicts
    def emit_result(event, result):
        with state_lock:
            stats["total_scanned"] += 1
            if result["verdict"] == "PHISHING":
                stats["phishing_found"] += 1
            elif result["verdict"] == "SUSPICIOUS":
                stats["suspicious_found"] += 1
            else:
                stats["safe_found"] += 1
            scan_history.appendleft(result)
        emit_to_all("new_scan",    result)
        emit_to_all("stats_update", dict(stats))

    mon.emit_fn  = emit_result
    mon.analyze_fn = lambda raw: analyze_email(raw, model_bundle)

    if mon.start():
        folder_monitors[folder] = mon
        return jsonify({"ok": True, "message": f"Monitoring: {folder}"})
    return jsonify({"ok": False, "message": "Could not start folder monitor"}), 500


@app.route("/api/monitor/folder/stop", methods=["POST"])
def stop_folder_monitor():
    data   = request.get_json(force=True)
    folder = data.get("folder_path", "").strip()
    mon    = folder_monitors.pop(folder, None)
    if mon:
        mon.stop()
        return jsonify({"ok": True, "message": f"Stopped monitoring: {folder}"})
    return jsonify({"ok": False, "message": "No monitor running for that folder"}), 404


@app.route("/api/monitor/imap/start", methods=["POST"])
def start_imap_monitor():
    global imap_monitor
    data     = request.get_json(force=True)
    provider = data.get("provider", "custom").lower()
    host     = data.get("host") or IMAP_SERVERS.get(provider, (None,))[0]
    port     = int(data.get("port", 993))
    username = data.get("username", "").strip()
    password = data.get("password", "").strip()
    folder   = data.get("folder", "INBOX")

    if not host:
        return jsonify({"ok": False, "message": f"Unknown provider: {provider}"}), 400
    if not username or not password:
        return jsonify({"ok": False, "message": "Username and password required"}), 400

    if imap_monitor:
        imap_monitor.stop()

    def emit_result(event, result):
        with state_lock:
            stats["total_scanned"] += 1
            if result["verdict"] == "PHISHING":   stats["phishing_found"] += 1
            elif result["verdict"] == "SUSPICIOUS": stats["suspicious_found"] += 1
            else:                                   stats["safe_found"] += 1
            scan_history.appendleft(result)
        emit_to_all("new_scan",    result)
        emit_to_all("stats_update", dict(stats))

    imap_monitor = ImapMonitor(
        host=host, port=port, username=username, password=password,
        analyze_fn=lambda raw: analyze_email(raw, model_bundle),
        emit_fn=emit_result, folder=folder,
    )
    result = imap_monitor.start()
    return jsonify(result)


@app.route("/api/monitor/imap/stop", methods=["POST"])
def stop_imap_monitor():
    global imap_monitor
    if imap_monitor:
        imap_monitor.stop()
        imap_monitor = None
        return jsonify({"ok": True, "message": "IMAP monitor stopped"})
    return jsonify({"ok": False, "message": "No IMAP monitor running"}), 404


@app.route("/api/monitor/status")
def monitor_status():
    return jsonify({
        "folder_monitors": list(folder_monitors.keys()),
        "imap_active":     imap_monitor is not None and imap_monitor._running,
    })


# ── WebSocket events ─────────────────────────────────────────

@socketio.on("connect")
def on_connect():
    emit("stats_update", dict(stats))
    emit("history", list(scan_history)[:50])
    emit("model_status", {
        "loaded":  model_bundle is not None,
        "metrics": get_model_metrics(),
    })
    logger.info(f"Client connected: {request.sid}")


@socketio.on("scan_email")
def on_scan_email(data):
    raw = data.get("raw_email", "").strip()
    if not raw:
        emit("scan_error", {"message": "Empty email content"})
        return
    result = process_and_emit(raw, source="websocket")
    emit("scan_result", result)


# ── Entry point ──────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs("model", exist_ok=True)
    load_model()

    print("\n" + "=" * 55)
    print("  PHISHGUARD — Real-Time Email Monitor")
    print("=" * 55)
    if model_bundle:
        m = get_model_metrics()
        print(f"  Model: LOADED  (Accuracy: {m.get('accuracy',0):.2%}  AUC: {m.get('auc',0):.4f})")
    else:
        print("  Model: NOT FOUND — Run python setup.py first")
        print("  (App will still work in heuristic-only mode)")
    print(f"\n  Dashboard: http://localhost:5000")
    print("=" * 55 + "\n")

    socketio.run(app, host="0.0.0.0", port=5000, debug=False, allow_unsafe_werkzeug=True)
