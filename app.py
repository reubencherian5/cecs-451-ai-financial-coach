#!/usr/bin/env python3
"""
AI Finance Coach - Lightweight Web Application & REST API
Built using Python standard library http.server (Zero external dependencies).
Provides REST endpoints and serves the modern interactive dashboard UI.
"""

import sys
import os
import json
import mimetypes
from http import HTTPStatus
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

# Ensure local imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.database import init_db, get_all_transactions, record_transaction
from src.seed_data import populate_seed_data
from src.classifier import classify_transaction
from src.financial_engine import get_financial_snapshot
from src.ai_coach import process_user_query

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")


class FinanceCoachRequestHandler(SimpleHTTPRequestHandler):
    """Handles REST API requests and serves static web assets."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=STATIC_DIR, **kwargs)

    def _send_json(self, data: dict, status: int = HTTPStatus.OK):
        """Helper to send JSON response with appropriate headers."""
        response_bytes = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response_bytes)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(response_bytes)

    def do_OPTIONS(self):
        """Handles CORS preflight checks."""
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        """Routes GET requests to API or static frontend."""
        parsed_url = urlparse(self.path)
        path = parsed_url.path

        if path == "/api/snapshot":
            snapshot = get_financial_snapshot()
            self._send_json(snapshot)
            return

        elif path == "/api/transactions":
            txs = get_all_transactions(limit=30)
            self._send_json({"transactions": txs})
            return

        elif path == "/" or path == "/index.html":
            self.path = "/index.html"
            return super().do_GET()

        else:
            # Delegate to standard file server for static files (.css, .js, icons)
            return super().do_GET()

    def do_POST(self):
        """Routes POST requests for chat, classification, and reset."""
        parsed_url = urlparse(self.path)
        path = parsed_url.path

        content_length = int(self.headers.get("Content-Length", 0))
        post_data = self.rfile.read(content_length)

        try:
            body = json.loads(post_data.decode("utf-8")) if post_data else {}
        except Exception:
            body = {}

        if path == "/api/chat":
            query = body.get("query", "").strip()
            if not query:
                self._send_json({"error": "Empty query provided"}, status=HTTPStatus.BAD_REQUEST)
                return

            result = process_user_query(query)
            self._send_json(result)
            return

        elif path == "/api/classify":
            desc = body.get("description", "").strip()
            if not desc:
                self._send_json({"error": "No description provided"}, status=HTTPStatus.BAD_REQUEST)
                return

            category, confidence, explanation = classify_transaction(desc)
            self._send_json({
                "description": desc,
                "category": category,
                "confidence": confidence,
                "explanation": explanation
            })
            return

        elif path == "/api/transactions":
            desc = str(body.get("description", "")).strip()
            raw_amount = body.get("amount")
            category = str(body.get("category", "")).strip()

            try:
                amount = float(raw_amount)
            except (TypeError, ValueError):
                self._send_json({"error": "Invalid amount provided"}, status=HTTPStatus.BAD_REQUEST)
                return

            if not desc or amount <= 0:
                self._send_json({"error": "Description and positive amount are required"}, status=HTTPStatus.BAD_REQUEST)
                return

            if category:
                confidence = 1.0
            else:
                category, confidence, _ = classify_transaction(desc)

            tx = record_transaction(desc, amount, category, confidence)
            snapshot = get_financial_snapshot()
            self._send_json(
                {"status": "success", "transaction": tx, "snapshot": snapshot},
                status=HTTPStatus.CREATED
            )
            return

        elif path == "/api/reset":
            populate_seed_data()
            self._send_json({"status": "success", "message": "Database reset to default seed data."})
            return

        else:
            self._send_json({"error": "Not Found"}, status=HTTPStatus.NOT_FOUND)


def run_server(port: int = 8000):
    """Initializes database, ensures seed data, and starts HTTP server."""
    init_db()
    # Check if data exists, if not populate
    snapshot = get_financial_snapshot()
    if snapshot["checking_balance"] == 0.0 and not snapshot["categories"]:
        print("[Setup] Seeding database with initial student profile...")
        populate_seed_data()

    server_address = ("0.0.0.0", port)
    httpd = ThreadingHTTPServer(server_address, FinanceCoachRequestHandler)
    print("=" * 65)
    print(f" AI FINANCE COACH WEB APP (CECS 451 PHASE 3 PROTOTYPE)")
    print(f" Server running at: http://localhost:{port}")
    print(f" Press Ctrl+C to stop the server")
    print("=" * 65)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Server] Shutting down gracefully...")
        httpd.server_close()


if __name__ == "__main__":
    port_arg = int(os.environ.get("PORT", 8000))
    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        port_arg = int(sys.argv[1])
    run_server(port_arg)
