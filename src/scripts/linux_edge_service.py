"""Run the loopback-only GlassID Linux edge HTTP simulation.

Example inside a Linux/WSL environment:
    python src/scripts/linux_edge_service.py --db outputs/linux_demo.sqlite3 --port 8765
Endpoints: GET /health and POST /identify (raw JPEG/PNG body, single frame).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from face_demo.edge_http import ALLOWED_HOSTS, serve  # noqa: E402
from face_demo.engine import GlassIDEngine  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "outputs" / "linux_demo.sqlite3")
    parser.add_argument("--host", default="127.0.0.1", choices=ALLOWED_HOSTS)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    engine = GlassIDEngine(args.db)
    try:
        server = serve(engine, host=args.host, port=args.port)
    except Exception:
        engine.close()
        raise
    print(json.dumps({"event": "listening", "host": args.host, "port": server.server_address[1],
                      "db": str(args.db.resolve())}), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()


if __name__ == "__main__":
    main()
