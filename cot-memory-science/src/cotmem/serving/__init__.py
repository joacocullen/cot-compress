"""Cliente y utilidades para hablar con un servidor vLLM OpenAI-compatible local.

En el cluster, el servidor se levanta DENTRO del job (localhost:8000, offline);
ver slurm/ y serving/serve_and_run.sh. El harness lo consume vía `ServingClient`.
"""

from .client import ServingClient, wait_for_server

__all__ = ["ServingClient", "wait_for_server"]
