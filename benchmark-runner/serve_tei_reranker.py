"""Expose one Infinity reranker to a TEI client that calls /info without a model."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream")
    parser.add_argument("model")
    args = parser.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def forward(self, path, **kwargs):
            try:
                result = requests.request(self.command, args.upstream.rstrip("/") + path,
                                          timeout=30, **kwargs)
            except requests.RequestException:
                self.send_error(502, "Infinity reranker unavailable")
                return
            self.send_response(result.status_code)
            self.send_header("Content-Type", result.headers.get("Content-Type", "application/json"))
            self.end_headers()
            self.wfile.write(result.content)

        def do_GET(self):
            if self.path == "/info":
                self.forward("/info", params={"model": args.model})
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path != "/rerank":
                self.send_error(404)
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.forward("/rerank", data=body, headers={"Content-Type": "application/json"})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        print(server.server_port, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
