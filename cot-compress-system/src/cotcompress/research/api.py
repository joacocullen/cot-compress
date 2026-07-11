"""HTTP API del control plane local de CoT-Compress Pro."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import AsyncIterator, Optional

from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, StreamingResponse

from .schemas import (
    BrokerChatRequest,
    ExperimentConfig,
    ExperimentPatch,
    ImportRequest,
    ModelDownloadRequest,
    RuntimeStartRequest,
    TERMINAL_RUN_STATES,
)
from .service import get_research_service
from .storage import utc_now


router = APIRouter(prefix="/api/research", tags=["research"])
internal_router = APIRouter(tags=["research-internal"], include_in_schema=False)
_RUNTIME_MUTATION_BLOCKING_STATES = {
    "queued",
    "preflight",
    "running",
    "pause_requested",
    "finalizing",
    "cancelling",
}


def _ensure_runtime_mutable() -> None:
    active = next(
        (
            run
            for run in get_research_service().list_runs()
            if run["state"] in _RUNTIME_MUTATION_BLOCKING_STATES
        ),
        None,
    )
    if active:
        raise HTTPException(
            status_code=409,
            detail=(
                f"el runtime está reservado por la corrida {active['id']} "
                f"en estado {active['state']}"
            ),
        )


@router.get("/catalog")
def catalog():
    return get_research_service().catalog()


@router.get("/readiness")
def readiness():
    return get_research_service().readiness()


@router.get("/runtime")
def runtime_status():
    return get_research_service().runtime.status()


@router.post("/runtime/start")
async def runtime_start(request: RuntimeStartRequest):
    _ensure_runtime_mutable()
    try:
        return await asyncio.to_thread(
            get_research_service().runtime.start,
            request.model_path,
            profile_id=request.profile_id,
            attach_if_compatible=request.attach_if_compatible,
        )
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/runtime/stop")
async def runtime_stop():
    _ensure_runtime_mutable()
    try:
        return await asyncio.to_thread(get_research_service().runtime.stop)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/setup/model", status_code=202)
def setup_model(request: ModelDownloadRequest):
    try:
        return get_research_service().setup.start_model_download(request.model_dump(mode="json"))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/setup/benchmarks/{benchmark_id}", status_code=202)
def setup_benchmark(benchmark_id: str):
    try:
        return get_research_service().setup.start_benchmark_setup(benchmark_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="benchmark desconocido") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/setup/jobs")
def setup_jobs():
    return get_research_service().store.list_setup_jobs()


@router.get("/setup/jobs/{job_id}")
def setup_job(job_id: str):
    job = get_research_service().store.get_setup_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="setup job no encontrado")
    return job


@router.post("/imports", status_code=201)
def import_bundle(request: ImportRequest):
    try:
        return get_research_service().import_bundle(request.model_dump(mode="json"))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/experiments", status_code=201)
def create_experiment(config: ExperimentConfig):
    return get_research_service().create_experiment(config)


@router.get("/experiments")
def list_experiments():
    return get_research_service().list_experiments()


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str):
    result = get_research_service().get_experiment(experiment_id)
    if not result:
        raise HTTPException(status_code=404, detail="experimento no encontrado")
    return result


@router.patch("/experiments/{experiment_id}")
def patch_experiment(experiment_id: str, patch: ExperimentPatch):
    try:
        result = get_research_service().patch_experiment(experiment_id, patch)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not result:
        raise HTTPException(status_code=404, detail="experimento no encontrado")
    return result


@router.delete("/experiments/{experiment_id}", status_code=204)
def delete_experiment(experiment_id: str):
    try:
        deleted = get_research_service().delete_experiment(experiment_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="experimento no encontrado")
    return None


@router.post("/experiments/{experiment_id}/validate")
def validate_experiment(experiment_id: str):
    try:
        return get_research_service().validate_experiment(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="experimento no encontrado") from exc


@router.post("/experiments/{experiment_id}/runs", status_code=202)
def launch_run(experiment_id: str):
    try:
        return get_research_service().launch_run(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="experimento no encontrado") from exc
    except ValueError as exc:
        detail = str(exc)
        try:
            detail = json.loads(detail)
        except json.JSONDecodeError:
            pass
        raise HTTPException(status_code=409, detail=detail) from exc


@router.get("/runs")
def list_runs():
    return get_research_service().list_runs()


@router.get("/runs/{run_id}")
def get_run(run_id: str):
    result = get_research_service().get_run(run_id)
    if not result:
        raise HTTPException(status_code=404, detail="corrida no encontrada")
    return result


@router.post("/runs/{run_id}/pause")
def pause_run(run_id: str):
    return _run_action(get_research_service().pause_run, run_id)


@router.post("/runs/{run_id}/resume")
def resume_run(run_id: str):
    return _run_action(get_research_service().resume_run, run_id)


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: str):
    return _run_action(get_research_service().cancel_run, run_id)


@router.post("/runs/{run_id}/retry-failed")
def retry_failed(run_id: str):
    return _run_action(get_research_service().retry_failed, run_id)


@router.get("/runs/{run_id}/results")
def run_results(run_id: str, download: bool = Query(default=False)):
    if download:
        try:
            path = get_research_service().export_results_json(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="corrida no encontrada") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return FileResponse(
            path,
            media_type="application/json",
            filename=f"cotcompress-{run_id}-results.json",
        )
    return _run_read(get_research_service().results, run_id)


@router.get("/runs/{run_id}/metrics")
def run_metrics(run_id: str):
    return _run_read(get_research_service().metrics, run_id)


@router.get("/runs/{run_id}/report")
def run_report(
    run_id: str,
    format: str = Query(default="json", pattern="^(json|html|markdown)$"),
    download: bool = Query(default=False),
):
    service = get_research_service()
    if download:
        try:
            path = service.report_artifact(run_id, format, require_terminal=True)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="corrida no encontrada") from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        extension = {"json": "json", "html": "html", "markdown": "md"}[format]
        media_type = {
            "json": "application/json",
            "html": "text/html",
            "markdown": "text/markdown",
        }[format]
        return FileResponse(
            path,
            media_type=media_type,
            filename=f"cotcompress-{run_id}-report.{extension}",
        )
    report = _run_read(service.report, run_id)
    if format == "html":
        path = service.report_artifact(run_id, format)
        return HTMLResponse(path.read_text())
    if format == "markdown":
        path = service.report_artifact(run_id, format)
        return PlainTextResponse(path.read_text(), media_type="text/markdown")
    return report


@router.post("/runs/{run_id}/report/narrative")
async def run_report_narrative(run_id: str):
    try:
        return await get_research_service().generate_narrative(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="corrida no encontrada") from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/runs/{run_id}/traces/{cell_id}")
def run_trace(run_id: str, cell_id: str):
    try:
        return get_research_service().trace(run_id, cell_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="corrida o celda no encontrada") from exc


@router.get("/runs/{run_id}/artifacts/{artifact_path:path}")
def run_artifact(run_id: str, artifact_path: str):
    service = get_research_service()
    run = service.store.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="corrida no encontrada")
    root = Path(run["artifact_dir"]).resolve()
    target = (root / artifact_path).resolve()
    if root not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="artifact no encontrado")
    return FileResponse(target)


@router.get("/runs/{run_id}/export")
def export_run(run_id: str):
    try:
        path = get_research_service().export_zip(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="corrida no encontrada") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return FileResponse(path, media_type="application/zip", filename=path.name)


@router.get("/compare")
def compare_runs(run_id: list[str] = Query(default=[])):
    try:
        return get_research_service().compare(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"corrida no encontrada: {exc.args[0]}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/runs/{run_id}/events")
async def run_events(
    run_id: str,
    request: Request,
    after: int = Query(default=0, ge=0),
    last_event_id: Optional[str] = Header(default=None, alias="Last-Event-ID"),
):
    service = get_research_service()
    if not service.store.get_run(run_id):
        raise HTTPException(status_code=404, detail="corrida no encontrada")
    cursor = after
    if last_event_id:
        try:
            cursor = max(cursor, int(last_event_id))
        except ValueError:
            raise HTTPException(status_code=400, detail="Last-Event-ID inválido")

    async def stream() -> AsyncIterator[bytes]:
        nonlocal cursor
        last_heartbeat = time.monotonic()
        while True:
            if await request.is_disconnected():
                return
            events = await asyncio.to_thread(service.store.list_events, run_id, after_id=cursor)
            for event in events:
                cursor = int(event["id"])
                yield _sse(event)
            run = await asyncio.to_thread(service.store.get_run, run_id)
            if run and run["state"] in TERMINAL_RUN_STATES and not events:
                return
            now = time.monotonic()
            if now - last_heartbeat >= 15:
                heartbeat = {
                    "id": None,
                    "type": "heartbeat",
                    "run_id": run_id,
                    "cell_id": run.get("current_cell_id") if run else None,
                    "timestamp": utc_now(),
                    "payload": {"state": run["state"] if run else "unknown"},
                }
                yield _sse(heartbeat, include_id=False)
                last_heartbeat = now
            await asyncio.sleep(0.15)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/internal/model/chat", include_in_schema=False)
async def internal_model_chat(request: BrokerChatRequest):
    try:
        return await get_research_service().broker.chat(request)
    except MemoryError as exc:
        raise HTTPException(status_code=507, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


internal_router.add_api_route(
    "/internal/research/model/chat",
    internal_model_chat,
    methods=["POST"],
    include_in_schema=False,
)


def _run_action(fn, run_id: str):
    try:
        return fn(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="corrida no encontrada") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def _run_read(fn, run_id: str):
    try:
        return fn(run_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="corrida no encontrada") from exc


def _sse(event: dict, *, include_id: bool = True) -> bytes:
    parts = []
    if include_id and event.get("id") is not None:
        parts.append(f"id: {event['id']}")
    parts.append(f"event: {event['type']}")
    parts.append("data: " + json.dumps(event, ensure_ascii=False, separators=(",", ":")))
    return ("\n".join(parts) + "\n\n").encode()
