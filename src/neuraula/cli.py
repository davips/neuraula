"""Command-line interface for launching, configuring, and benchmarking NeurAula."""

from __future__ import annotations

import argparse
import os
import sys
import time

import uvicorn


def _run_bench() -> int:
    from neuraula import HopfieldNetwork, KohonenSOM, MLP, backend_info
    from neuraula.models.datasets import (
        make_hopfield_patterns,
        make_mlp_dataset,
        make_som_dataset,
    )

    info = backend_info()
    print(f"NeurAula backend: {info['backend']}")

    X, y = make_mlp_dataset("xor", n_samples=120, seed=42)
    mlp = MLP([2, 8, 4, 1], ["tanh", "tanh", "sigmoid"], learning_rate=0.4, seed=42)
    t0 = time.perf_counter()
    mlp.train(X, y, epochs=1000)
    dt_mlp = (time.perf_counter() - t0) * 1000
    print(
        f"  MLP (2-8-4-1, 1000 epochs, {mlp.num_neurons}N/{mlp.num_synapses}S): "
        f"{dt_mlp:.2f} ms | acc={mlp.accuracy:.2%}"
    )

    Xs, _ = make_som_dataset("rgb_colors", n_samples=160, seed=42)
    som = KohonenSOM(10, 10, 3, seed=42)
    som.init_from_data(Xs)
    t0 = time.perf_counter()
    som.train(Xs, epochs=50, total_epochs=50)
    dt_som = (time.perf_counter() - t0) * 1000
    print(
        f"  Kohonen SOM (10x10, 50 epochs, {som.num_neurons}N/{som.num_synapses}S): "
        f"{dt_som:.2f} ms | qe={som.qe_history[-1]:.4f}"
    )

    bank = make_hopfield_patterns(["T", "X", "O"])
    hop = HopfieldNetwork(5, 5, seed=42)
    hop.train(bank["patterns"], bank["names"])
    t0 = time.perf_counter()
    for _ in range(100):
        hop.set_state(bank["patterns"][0])
        hop.corrupt_state(0.24, seed=1)
        hop.recall(mode="async", max_steps=60)
    dt_hop = (time.perf_counter() - t0) * 1000
    print(
        f"  Hopfield (5x5, 100 async recalls, {hop.num_neurons}N/{hop.num_synapses}S): "
        f"{dt_hop:.2f} ms"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="neuraula",
        description="NeurAula — Visual node-graph studio for neural networks.",
    )
    sub = parser.add_subparsers(dest="command")

    serve_cmd = sub.add_parser("serve", help="Start the NeurAula graphical web studio.")
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    serve_cmd.add_argument(
        "--no-reload",
        action="store_true",
        help="Disable automatic reload when package source files change.",
    )
    serve_cmd.add_argument(
        "--google-client-id",
        default="",
        help="Optional Google OAuth2 Client ID for 1-click Google Drive login.",
    )

    auth_cmd = sub.add_parser(
        "auth-setup",
        help="Register a Google OAuth client_secret.json (or CLIENT_ID) once on this host.",
    )
    auth_cmd.add_argument(
        "source",
        help="Path to downloaded Google OAuth client_secret_*.json (Desktop or Web) or CLIENT_ID",
    )

    sub.add_parser("bench", help="Run a headless benchmark of MLP, Kohonen SOM, and Hopfield.")

    args = parser.parse_args(argv)
    if args.command == "bench":
        return _run_bench()

    if args.command == "auth-setup":
        from neuraula.web.storage_and_oauth import save_oauth_client_config

        saved_path = save_oauth_client_config(args.source)
        print(f"Saved host Google OAuth configuration to {saved_path}")
        return 0

    if args.command in (None, "serve"):
        host = getattr(args, "host", "127.0.0.1")
        port = getattr(args, "port", 8000)
        no_reload = getattr(args, "no_reload", False)
        g_cid = getattr(args, "google_client_id", "")
        if g_cid:
            os.environ["NEURAULA_GOOGLE_CLIENT_ID"] = g_cid
        print(f"Starting NeurAula Visual Studio at http://{host}:{port}")
        uvicorn.run("neuraula.web.app:app", host=host, port=port, reload=not no_reload)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
