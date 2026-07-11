"""Generación de figuras para el paper ACL.

Consumen un dict ``results_by_condition: {nombre_condición: [RunResult, ...]}``.
matplotlib se importa adentro de cada función para no exigirlo al importar el módulo.
"""

from __future__ import annotations

import os
from typing import Dict, List

from ..metrics import metrics as M

# Eje de compresión, de menor a mayor pérdida de información (+ baseline discard).
COMPRESSION_AXIS = ["full_cot", "structured", "summary", "caveman", "answer_only", "discard"]


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _ensure_dir(out: str):
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)


def _ordered(results_by_condition: Dict[str, List], axis=COMPRESSION_AXIS):
    return [c for c in axis if c in results_by_condition] + [
        c for c in results_by_condition if c not in axis
    ]


def plot_inverted_u(results_by_condition, *, out: str = "results/inverted_u.pdf", k: int = 1):
    """Desempeño vs. eje de compresión (H1), con IC bootstrap. Doble panel:
    éxito final y utilidad futura (N+k)."""
    plt = _mpl()
    _ensure_dir(out)
    conds = _ordered(results_by_condition)

    def series(metric):
        ys, los, his = [], [], []
        for c in conds:
            runs = results_by_condition[c]
            if metric == "perf":
                vals = [M.final_correct(r) for r in runs]
            else:
                vals = []
                for r in runs:
                    vals += [
                        (1.0 if log.correct else 0.0)
                        for log in r.logs
                        if log.turn_idx >= k and log.depends_on_prev and log.correct is not None
                    ]
            y = sum(vals) / len(vals) if vals else float("nan")
            lo, hi = M.bootstrap_ci(vals)
            ys.append(y)
            los.append(y - lo)
            his.append(hi - y)
        return ys, [los, his]

    fig, ax = plt.subplots(figsize=(7, 4))
    for metric, label, mk in [("perf", "Éxito final", "o-"), ("fut", f"Utilidad futura (N+{k})", "s--")]:
        ys, err = series(metric)
        ax.errorbar(range(len(conds)), ys, yerr=err, fmt=mk, capsize=3, label=label)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds, rotation=20, ha="right")
    ax.set_ylabel("Desempeño")
    ax.set_xlabel("Eje de compresión (← más información | menos información →)")
    ax.set_title("H1: ¿U invertida en el eje de compresión?")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_pareto(results_by_condition, *, out: str = "results/pareto.pdf"):
    """Desempeño vs. tokens de contexto amortizados (frente de Pareto)."""
    plt = _mpl()
    _ensure_dir(out)
    conds = _ordered(results_by_condition)
    pts = {c: M.pareto_point(results_by_condition[c]) for c in conds}

    fig, ax = plt.subplots(figsize=(6, 4))
    for c in conds:
        toks, perf = pts[c]
        ax.scatter(toks, perf, s=60)
        ax.annotate(c, (toks, perf), textcoords="offset points", xytext=(5, 4), fontsize=8)

    # Frente de Pareto (maximizar perf, minimizar tokens).
    ordered = sorted((p for p in pts.values() if p[0] == p[0]), key=lambda t: t[0])
    frontier, best = [], -1.0
    for toks, perf in ordered:
        if perf > best:
            frontier.append((toks, perf))
            best = perf
    if frontier:
        fx, fy = zip(*frontier)
        ax.plot(fx, fy, "k--", alpha=0.5, label="Frente de Pareto")
        ax.legend()
    ax.set_xlabel("Tokens de contexto (medios por conversación)")
    ax.set_ylabel("Desempeño")
    ax.set_title("Costo amortizado: desempeño vs. tokens")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def error_survival_stats(run_results):
    """(tasa de supervivencia del error, fallo posterior | sobrevivió, | no sobrevivió)."""
    survived, surv_then_fail, nosurv_then_fail = [], [], []
    for r in run_results:
        logs = r.logs
        for i, log in enumerate(logs):
            if log.injected_error_span is None:
                continue
            survived.append(1.0 if log.error_survived else 0.0)
            nxt = next((x for x in logs[i + 1:] if x.depends_on_prev and x.correct is not None), None)
            if nxt is not None:
                fail = 0.0 if nxt.correct else 1.0
                (surv_then_fail if log.error_survived else nosurv_then_fail).append(fail)
    mean = lambda xs: (sum(xs) / len(xs)) if xs else float("nan")  # noqa: E731
    return mean(survived), mean(surv_then_fail), mean(nosurv_then_fail)


def plot_error_survival(results_by_condition, *, out: str = "results/error_survival.pdf"):
    """Supervivencia del error inyectado por estrategia y su efecto en el turno N+1."""
    plt = _mpl()
    _ensure_dir(out)
    conds = _ordered(results_by_condition)
    surv, fail_s, fail_ns = [], [], []
    for c in conds:
        s, fs, fns = error_survival_stats(results_by_condition[c])
        surv.append(s)
        fail_s.append(fs)
        fail_ns.append(fns)

    import numpy as np

    x = np.arange(len(conds))
    w = 0.27
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(x - w, surv, w, label="Supervivencia del error")
    ax.bar(x, fail_s, w, label="Fallo N+1 | error sobrevivió")
    ax.bar(x + w, fail_ns, w, label="Fallo N+1 | error filtrado")
    ax.set_xticks(x)
    ax.set_xticklabels(conds, rotation=20, ha="right")
    ax.set_ylabel("Proporción")
    ax.set_title("Mecanismo: ¿la compresión filtra el error y eso evita el fallo?")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out
