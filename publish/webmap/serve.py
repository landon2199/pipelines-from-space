"""View the Group 10 web map page on this computer.

Run:   python serve.py        then open http://127.0.0.1:8393 in a browser.
Stop:  Ctrl+C.

Why this file exists: the map reads the pipeline tile file in small pieces (HTTP "range requests"),
and Python's built-in web server cannot answer those. This one can. It only reads files in this
folder and only listens on this computer (127.0.0.1).
"""

import os
import re
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

PORT = 8393


class RangeHandler(SimpleHTTPRequestHandler):
    range_left = None

    def send_head(self):
        self.range_left = None
        header = self.headers.get("Range")
        path = self.translate_path(self.path)
        match = re.match(r"bytes=(\d*)-(\d*)$", header.strip()) if header else None
        if not match or not os.path.isfile(path) or match.group(1) == match.group(2) == "":
            return super().send_head()
        size = os.path.getsize(path)
        first, last = match.groups()
        if first == "":  # "bytes=-500" means the last 500 bytes
            start, end = max(0, size - int(last)), size - 1
        else:
            start, end = int(first), min(int(last), size - 1) if last else size - 1
        if start > end or start >= size:
            self.send_error(416, "Requested range not satisfiable")
            return None
        handle = open(path, "rb")
        handle.seek(start)
        self.range_left = end - start + 1
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(self.range_left))
        self.end_headers()
        return handle

    def copyfile(self, source, outputfile):
        if self.range_left is None:
            return super().copyfile(source, outputfile)
        left = self.range_left
        while left > 0:
            chunk = source.read(min(65536, left))
            if not chunk:
                break
            outputfile.write(chunk)
            left -= len(chunk)

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    server = ThreadingHTTPServer(("127.0.0.1", PORT), partial(RangeHandler, directory=folder))
    print(f"Serving {folder}\nOpen http://127.0.0.1:{PORT}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
