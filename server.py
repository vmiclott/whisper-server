import argparse
import logging
from contextlib import asynccontextmanager

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel
from uvicorn.config import LOGGING_CONFIG

logger = logging.getLogger("uvicorn")

parser = argparse.ArgumentParser()
parser.add_argument("--port", default=8080, type=int, help="Port for the server")
parser.add_argument(
    "--model-size",
    default="tiny",
    choices=["tiny", "small", "base", "medium", "large", "turbo"],
    help="Whisper model size",
)
parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Device")
parser.add_argument(
    "--compute-type",
    default="int8",
    choices=["int8", "int8_float16", "float16", "float32"],
    help="Compute type",
)
parser.add_argument(
    "--log-level",
    default="INFO",
    choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    help="Logging level",
)


def create_app(args) -> FastAPI:
    model_size = args.model_size
    device = args.device
    compute_type = args.compute_type

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        logger.info(f"Loading model: {model_size}")
        yield

    app = FastAPI(lifespan=lifespan)

    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    @app.get("/health")
    async def health():
        return {"status": "ok", "model": model_size, "device": device}

    @app.post("/transcribe")
    async def transcribe(request: Request):
        try:
            audio = await request.body()
            logger.debug(f"Received request: {len(audio)} audio bytes")

            if len(audio) == 0:
                return JSONResponse(
                    content={
                        "segments": None,
                        "info": None,
                    }
                )

            audio_np = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0

            logger.debug(
                f"Audio: {len(audio_np)} samples, {len(audio_np) / 16000:.2f}s"
            )

            import time

            start = time.perf_counter()
            segments, info = model.transcribe(
                audio_np,
                vad_filter=False,
                language="en",
            )
            latency_ms = (time.perf_counter() - start) * 1000
            logger.debug(f"Inference latency: {latency_ms:.0f}ms")

            response = JSONResponse(
                content={
                    "segments": [
                        {
                            "id": s.id,
                            "seek": s.seek,
                            "start": s.start,
                            "end": s.end,
                            "text": s.text,
                            "tokens": s.tokens,
                            "avg_logprob": s.avg_logprob,
                            "compression_ratio": s.compression_ratio,
                            "no_speech_prob": s.no_speech_prob,
                            "words": s.words,
                            "temperature": s.temperature,
                        }
                        for s in segments
                    ],
                    "info": {
                        "language": info.language,
                        "language_probability": info.language_probability,
                    },
                }
            )
            logger.debug(f"Sending response: {bytes(response.body).decode()}")
            return response
        except Exception as e:
            logger.error(f"Transcription error: {e}")
            return JSONResponse(content={"error": str(e)}, status_code=500)

    return app


def main():
    args = parser.parse_args()

    log_config = LOGGING_CONFIG.copy()
    log_config["loggers"]["uvicorn"]["level"] = args.log_level

    app = create_app(args)
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=args.port,
        log_config=log_config,
    )


if __name__ == "__main__":
    main()
