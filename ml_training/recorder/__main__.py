import argparse
import sys
import webbrowser
from pathlib import Path

from .server import serve
from .store import Problem

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Record chords on the guitar, on this laptop only.")
    ap.add_argument("--folder", type=Path, default=Path.home() / "wilsify-recordings", help="where the recordings go")
    ap.add_argument("--port", type=int, default=4190)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    try:
        server = serve(args.folder, args.port)
    except Problem as e:
        sys.exit(str(e))
    except OSError:
        sys.exit(f"Port {args.port} is busy. The recorder may already be open: http://127.0.0.1:{args.port}")
    address = f"http://127.0.0.1:{server.server_address[1]}"
    print(f"Recorder: {address}\nRecordings: {args.folder}\nClose this window to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
