#!/usr/bin/env python3
"""GAR-v2 / GAR-Lite interactive demo. Run ./run.sh --help."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import threading
import time
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image

from paths import ASSETS_DIR, FRONTEND_DIR
from hf_backend import DEFAULT_MODELS, Engine, Segmenter
from regions import MAX_REGIONS, decode_image, encode_png, make_question, region_masks
from vllm_client import DEFAULT_SERVICES, ServiceError, VLLMEngine, load_services

LOG = logging.getLogger(__name__)


class Region(BaseModel):
    box: list[float] | None = Field(default=None, min_length=4, max_length=4)
    mask: str | None = Field(default=None, max_length=17_000_000)


class GenerateRequest(BaseModel):
    image: str = Field(max_length=17_000_000)
    regions: list[Region] = Field(default_factory=list, max_length=MAX_REGIONS)
    question: str = Field(default="", max_length=3000)
    task: Literal["caption", "question", "relation", "whole"] = "caption"
    max_tokens: int = Field(default=512, ge=16, le=1024)


class PrepareSegmentsRequest(BaseModel):
    image: str = Field(max_length=17_000_000)


class SegmentRequest(PrepareSegmentsRequest):
    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)


def create_app(engine=None, segmenter=None, *, ui_only=False):
    app = FastAPI(title="GAR-v2 / GAR-Lite Demo")
    engine, segmenter = engine or VLLMEngine(), segmenter or Segmenter()
    lock = threading.Lock()
    app.state.engine = engine
    mask_file = ASSETS_DIR / "example_masks.json"
    example_masks = json.loads(mask_file.read_text()) if mask_file.exists() else {}

    @app.get("/api/config")
    def config():
        return {"models": [{"id": key, "label": v[0], "kind": v[1]} for key, v in engine.models.items()],
                "max_regions": MAX_REGIONS, "ui_only": ui_only, "active_model": engine.active,
                "backend": getattr(engine, "backend", "hf"),
                "segmentation": bool(segmenter.path) and not ui_only,
                "catalog": json.loads((ASSETS_DIR / "catalog.json").read_text()),
                "examples": [f"/static/examples/{p.name}" for p in sorted((ASSETS_DIR / "examples").glob("*.jpg"))]}

    @app.get("/api/health")
    def health():
        return {"status": "ok", "busy": lock.locked(), "active_model": engine.active, "ui_only": ui_only,
                "backend": getattr(engine, "backend", "hf")}

    @app.get("/api/services")
    def services():
        return engine.status() if isinstance(engine, VLLMEngine) else {}

    @app.post("/api/generate")
    def generate(req: GenerateRequest):
        if ui_only:
            raise HTTPException(503, "Inference is disabled in preview mode. Start the server without --ui-only.")
        try:
            image = decode_image(req.image)
            if req.task == "whole" and req.regions:
                raise ValueError("Image VQA requests must not include regions.")
            if req.task != "whole" and not req.regions:
                raise ValueError("Select a region in the image first.")
            if req.task == "caption" and len(req.regions) != 1:
                raise ValueError("Description supports exactly one region. Use Region VQA or Multi-Region for multiple regions.")
            if req.task == "relation" and len(req.regions) < 2:
                raise ValueError("Multi-Region requires at least two regions.")
            if req.task in ("question", "whole") and not req.question.strip():
                raise ValueError("Enter a question.")
            if any((r.mask is None) == (r.box is None) for r in req.regions):
                raise ValueError("Each region must contain exactly one box or mask.")
            masks, boxes = region_masks([r.model_dump() for r in req.regions], image)
            # Mixed inputs retain exact masks and turn boxes into rectangular masks.
            model_id = "gar-v2-4b" if any(r.mask is not None for r in req.regions) else "gar-lite-4b"
            question = make_question(req.question, len(boxes), req.task)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if model_id not in engine.models:
            raise HTTPException(503, f"Automatic routing requires {model_id}. Check the resident service configuration.")
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "The model is processing another request. Please try again shortly.")
        try:
            started = time.monotonic()
            result = engine.generate(model_id, image, masks, boxes, question,
                                     "question" if req.task == "relation" else req.task, req.max_tokens)
            return {**result, "elapsed": round(time.monotonic() - started, 2), "model": model_id}
        except ServiceError as exc:
            raise HTTPException(503, str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            LOG.exception("Generation failed")
            raise HTTPException(500, "Inference failed. Check the server logs or try a smaller image.") from exc
        finally:
            lock.release()

    @app.post("/api/segments/prepare")
    def prepare_segments(req: PrepareSegmentsRequest):
        if ui_only or not segmenter.path:
            raise HTTPException(503, "Mask preparation is unavailable. Please use Box.")
        try:
            image = decode_image(req.image)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        key = hashlib.sha256(req.image.encode()).hexdigest()
        if key in example_masks:
            return {"masks": example_masks[key]}
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "Another request is being processed. Please try again shortly.")
        try:
            return segmenter.prepare(image)
        except Exception as exc:
            LOG.exception("SAM preparation failed")
            raise HTTPException(503, "Unable to prepare masks. Please retry Point Mask or use Box.") from exc
        finally:
            lock.release()

    @app.post("/api/segment")
    def segment(req: SegmentRequest):
        if ui_only or not segmenter.path:
            raise HTTPException(503, "Point Mask is unavailable. Please use Box.")
        try:
            image = decode_image(req.image)
            if not (0 <= req.x < image.width and 0 <= req.y < image.height):
                raise ValueError("The selected point is outside the image.")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "Another request is being processed. Please try again shortly.")
        try:
            mask = segmenter.predict(image, req.x, req.y)
            if not mask.any():
                raise ValueError("No object found. Click another point or use Box.")
            return {"mask": encode_png(Image.fromarray(mask))}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except Exception as exc:
            LOG.exception("SAM segmentation failed")
            raise HTTPException(503, "SAM loading or segmentation failed. Check the server logs or use Box.") from exc
        finally:
            lock.release()

    app.mount("/static/examples", StaticFiles(directory=ASSETS_DIR / "examples"), name="examples")
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

    @app.get("/")
    def index():
        from fastapi.responses import FileResponse
        return FileResponse(FRONTEND_DIR / "index.html")

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("vllm", "hf"), default="vllm")
    parser.add_argument("--services-config", type=Path, default=DEFAULT_SERVICES)
    parser.add_argument("--sam-model", default="facebook/sam-vit-base", help="Local HF SAM directory or model ID")
    parser.add_argument("--sam-device", default="cpu")
    parser.add_argument("--no-sam", action="store_true")
    parser.add_argument("--ui-only", action="store_true", help="Preview UI without loading model weights")
    parser.add_argument("--image-tokens", type=int, default=4352)
    for key in DEFAULT_MODELS:
        parser.add_argument(f"--{key}", help=f"Override {key}: exported local model directory or HF repo ID")
    args = parser.parse_args()
    if not 256 <= args.image_tokens <= 4352:
        parser.error("--image-tokens must be between 256 and 4352")
    models = DEFAULT_MODELS.copy()
    for key, (label, kind, path) in models.items():
        models[key] = label, kind, getattr(args, key.replace("-", "_")) or path
    logging.basicConfig(level=logging.INFO)
    if args.backend == "vllm" and any(getattr(args, key.replace("-", "_")) for key in DEFAULT_MODELS):
        parser.error("Configure vLLM weights in the service configuration; --gar-* arguments only apply to --backend hf.")
    engine = (VLLMEngine(load_services(args.services_config), args.image_tokens) if args.backend == "vllm"
              else Engine(models, args.device, args.image_tokens))
    import uvicorn
    uvicorn.run(create_app(engine, Segmenter("" if args.no_sam else args.sam_model, args.sam_device), ui_only=args.ui_only),
                host=args.host, port=args.port)


if __name__ == "__main__":
    main()
