# -*- coding: utf-8 -*-
"""
email_monitor.py — Real-time email folder and IMAP inbox watcher.
Uses watchdog for folder monitoring and imapclient for IMAP.
Emits events via Flask-SocketIO when new emails arrive.
"""

import os
import sys
import email
import email.policy
import threading
import time
import logging

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

logger = logging.getLogger("email_monitor")

# ─────────────────────────────────────────────────────────────
#  Folder Monitor (watchdog)
# ─────────────────────────────────────────────────────────────

class EmlFolderMonitor:
    """Watches a local folder for new .eml files and analyzes them."""

    def __init__(self, folder_path: str, analyze_fn, emit_fn):
        self.folder_path = folder_path
        self.analyze_fn  = analyze_fn
        self.emit_fn     = emit_fn
        self._observer   = None
        self._running    = False
        self._seen_files = set()

    def _scan_existing(self):
        try:
            for fname in os.listdir(self.folder_path):
                self._seen_files.add(fname)
        except Exception:
            pass

    def start(self):
        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler

            self._scan_existing()
            self._running = True

            monitor = self

            class Handler(FileSystemEventHandler):
                def on_created(self, event):
                    if not event.is_directory and event.src_path.endswith((".eml", ".txt")):
                        fname = os.path.basename(event.src_path)
                        if fname not in monitor._seen_files:
                            monitor._seen_files.add(fname)
                            time.sleep(0.3)  # let file finish writing
                            monitor._process_file(event.src_path)

                def on_moved(self, event):
                    if not event.is_directory and event.dest_path.endswith((".eml", ".txt")):
                        monitor._process_file(event.dest_path)

            self._observer = Observer()
            self._observer.schedule(Handler(), self.folder_path, recursive=False)
            self._observer.start()
            logger.info(f"Folder monitor started: {self.folder_path}")
            return True
        except ImportError:
            logger.warning("watchdog not installed. Falling back to polling.")
            threading.Thread(target=self._poll_loop, daemon=True).start()
            return True
        except Exception as e:
            logger.error(f"Folder monitor error: {e}")
            return False

    def _poll_loop(self):
        """Polling fallback when watchdog unavailable."""
        while self._running:
            try:
                current = set(os.listdir(self.folder_path))
                new_files = current - self._seen_files
                for fname in new_files:
                    if fname.endswith((".eml", ".txt")):
                        self._process_file(os.path.join(self.folder_path, fname))
                self._seen_files = current
            except Exception:
                pass
            time.sleep(2)

    def _process_file(self, path: str):
        try:
            with open(path, "rb") as f:
                raw = f.read().decode("utf-8", errors="replace")
            result = self.analyze_fn(raw)
            result["source"] = f"folder:{os.path.basename(path)}"
            self.emit_fn("new_scan", result)
            logger.info(f"Processed: {path} -> {result['verdict']}")
        except Exception as e:
            logger.error(f"Error processing {path}: {e}")

    def stop(self):
        self._running = False
        if self._observer:
            self._observer.stop()
            self._observer.join()


# ─────────────────────────────────────────────────────────────
#  IMAP Monitor
# ─────────────────────────────────────────────────────────────

IMAP_SERVERS = {
    "gmail":   ("imap.gmail.com",   993),
    "outlook": ("outlook.office365.com", 993),
    "yahoo":   ("imap.mail.yahoo.com",   993),
    "hotmail": ("imap-mail.outlook.com", 993),
    "icloud":  ("imap.mail.me.com",      993),
    "custom":  (None, 993),
}


class ImapMonitor:
    """Monitors an IMAP inbox for new emails and analyzes them in real-time."""

    def __init__(self, host: str, port: int, username: str, password: str,
                 analyze_fn, emit_fn, folder: str = "INBOX", poll_secs: int = 15):
        self.host       = host
        self.port       = port
        self.username   = username
        self.password   = password
        self.analyze_fn = analyze_fn
        self.emit_fn    = emit_fn
        self.folder     = folder
        self.poll_secs  = poll_secs
        self._running   = False
        self._thread    = None
        self._seen_uids = set()

    def start(self) -> dict:
        try:
            import imapclient
            client = imapclient.IMAPClient(self.host, port=self.port, ssl=True, timeout=10)
            client.login(self.username, self.password)
            client.select_folder(self.folder)
            # Seed with current UIDs (don't re-scan existing)
            uids = client.search(["ALL"])
            self._seen_uids = set(uids[-100:])  # last 100 as baseline
            client.logout()

            self._running = True
            self._thread  = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
            return {"ok": True, "message": f"Monitoring {self.username} ({self.folder})"}
        except ImportError:
            return {"ok": False, "message": "imapclient not installed. Run: pip install imapclient"}
        except Exception as e:
            return {"ok": False, "message": str(e)}

    def _run(self):
        import imapclient
        while self._running:
            try:
                client = imapclient.IMAPClient(self.host, port=self.port, ssl=True, timeout=10)
                client.login(self.username, self.password)
                client.select_folder(self.folder)

                all_uids = set(client.search(["ALL"]))
                new_uids = all_uids - self._seen_uids

                for uid in new_uids:
                    try:
                        msgs = client.fetch([uid], ["RFC822"])
                        raw  = msgs[uid][b"RFC822"].decode("utf-8", errors="replace")
                        result = self.analyze_fn(raw)
                        result["source"] = f"imap:{self.folder}"
                        self.emit_fn("new_scan", result)
                        logger.info(f"IMAP UID {uid}: {result['verdict']}")
                    except Exception as e:
                        logger.warning(f"Could not fetch UID {uid}: {e}")

                self._seen_uids = all_uids
                client.logout()
            except Exception as e:
                logger.error(f"IMAP monitor error: {e}")

            # Wait before next poll
            for _ in range(self.poll_secs * 2):
                if not self._running:
                    break
                time.sleep(0.5)

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
