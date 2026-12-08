"""Command-line interface for launching the NeurAula visual studio."""

from __future__ import annotations

import argparse
import sys

import uvicorn


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="neuraula",
        description="NeurAula — Visual node-graph studio for MLP, Kohonen SOM, and Hopfield networks.",
    )
    sub = parser.add_subparsers(dest="command")

    serve_cmd = sub.add_parser("serve", help="Start the NeurAula graphical web studio.")
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    serve_cmd.add_argument("--reload", action="store_true", help="Enable auto-reload for dev.")

    args = parser.parse_args(argv)
    if args.command in (None, "serve"):
        host = getattr(args, "host", "127.0.0.1")
        port = getattr(args, "port", 8000)
        reload_flag = getattr(args, "reload", False)
        print(f"Starting NeurAula Visual Studio at http://{host}:{port}")
        uvicorn.run("neuraula.web.app:app", host=host, port=port, reload=reload_flag)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
