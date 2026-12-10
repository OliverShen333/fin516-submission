"""Serve a copy of the report with linecheck.js (next to this file) injected; print POSTed results.
Usage: linecheck_server.py REPORT_DIR PORT OUTFILE
Then load http://127.0.0.1:PORT/check.html at 390 and 1280 px (headless Firefox --screenshot is enough);
OUTFILE receives 'LINECHECK width=.. checked=.. over3=.. hscroll=..' plus one line per element over 3 lines."""
# Load the single package configuration before resolving research paths.
import sys as _fin_sys
from pathlib import Path as _FinPath
_fin_package = next(p for p in _FinPath(__file__).resolve().parents if (p / "config.py").is_file())
_fin_sys.path.insert(0, str(_fin_package))
import config as _fin_config
import http.server, sys, functools, os
root, port, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
JS = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'linecheck.js')).read()


class H(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith('/check.html'):
            s = open(root + '/index.html').read().replace('</body>', '<script>' + JS + '</script></body>')
            b = s.encode(); self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8'); self.end_headers(); self.wfile.write(b)
        else:
            super().do_GET()

    def do_POST(self):
        b = self.rfile.read(int(self.headers['Content-Length'])).decode()
        open(out, 'a').write(b + '\n'); self.send_response(200); self.end_headers()

    def log_message(self, *a):
        pass


http.server.HTTPServer(('127.0.0.1', port), functools.partial(H, directory=root)).serve_forever()
