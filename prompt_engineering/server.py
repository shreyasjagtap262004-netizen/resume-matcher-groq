from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from analyzer import analyze_all, extract_resume_text

STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="Job Description Analyzer & Resume Matcher",
    description="Extract structured job requirements and compute resume-to-job recommendation percentage.",
    version="1.0.0",
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_frontend() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
async def health_check() -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "groq_configured": bool(os.getenv("GROQ_API_KEY")),
        }
    )


@app.post("/api/extract-resume")
async def extract_resume_endpoint(resume_file: UploadFile = File(...)) -> JSONResponse:
    if not resume_file.filename:
        raise HTTPException(status_code=400, detail="No resume file selected.")

    content = await resume_file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded resume file is empty.")

    try:
        extracted_text = await run_in_threadpool(
            extract_resume_text, resume_file.filename, content
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to read resume file: {exc}"
        ) from exc

    if not extracted_text:
        raise HTTPException(
            status_code=400,
            detail="Could not extract readable text from the file. Try pasting your resume text instead.",
        )

    return JSONResponse(
        {
            "filename": resume_file.filename,
            "text": extracted_text,
            "char_count": len(extracted_text),
        }
    )


@app.post("/api/analyze")
async def analyze_endpoint(
    job_description: str = Form(...),
    resume_text: Optional[str] = Form(default=""),
    resume_file: Optional[UploadFile] = File(default=None),
) -> JSONResponse:
    cleaned_description = (job_description or "").strip()
    if not cleaned_description:
        raise HTTPException(
            status_code=400, detail="Please enter a job description to analyze."
        )

    final_resume_text = (resume_text or "").strip()

    if resume_file and resume_file.filename:
        file_bytes = await resume_file.read()
        if file_bytes:
            try:
                extracted = await run_in_threadpool(
                    extract_resume_text, resume_file.filename, file_bytes
                )
                if extracted:
                    final_resume_text = extracted
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to parse uploaded resume: {exc}",
                ) from exc

    try:
        structured_job, match_recommendation = await run_in_threadpool(
            analyze_all,
            cleaned_description,
            final_resume_text if final_resume_text else None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {exc}",
        ) from exc

    return JSONResponse(
        {
            "structured_job": structured_job.model_dump(),
            "match_recommendation": (
                match_recommendation.model_dump() if match_recommendation else None
            ),
            "resume_included": bool(final_resume_text),
        }
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
