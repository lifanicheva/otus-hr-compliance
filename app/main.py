import asyncio
import io
import logging
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator
from docx import Document

from app.graph import compile_graph
from app.llm import Ollama
from app.observability import client, finish, observe
from app.retrieval import Retriever, WIKI
from hr_core.assistant import handle

LOG = logging.getLogger("uvicorn.error").getChild("hr.api")


@asynccontextmanager
async def lifespan(app):
    llm = Ollama()
    try:
        retriever = await asyncio.to_thread(Retriever)
        app.state.graph = compile_graph(llm, retriever)
        yield
    finally:
        llm.http.close()
        tracer = client()
        if tracer:
            await asyncio.to_thread(tracer.flush)


app = FastAPI(title="HR Compliance Assistant", lifespan=lifespan)


class Ask(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=2, max_length=1200)
    on_date: date = Field(default_factory=date.today)

    @field_validator("question")
    @classmethod
    def clean_question(cls, value):
        trimmed = value.strip()
        if len(trimmed) < 2:
            raise ValueError("Введите вопрос.")
        return trimmed


class HrRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request: dict


@app.get("/health")
def health(request: Request):
    return {"ready": hasattr(request.app.state, "graph"), "langfuse_configured": client() is not None}


@app.get("/wiki/{filename}")
def get_wiki(filename: str):
    path = WIKI / Path(filename).name
    if path.name != filename or path.suffix != ".md" or not path.is_file():
        return JSONResponse(status_code=404, content={"error": "Источник не найден."})
    return FileResponse(path, media_type="text/plain; charset=utf-8")


@app.post("/v1/ask")
def ask(body: Ask, request: Request):
    request_id = uuid4().hex
    with observe("hr-ask", data={"request_id": request_id, "effective_date": body.on_date.isoformat()}) as span:
        try:
            result = request.app.state.graph.invoke({
                "question": body.question, "on_date": body.on_date,
            })["result"]
        except Exception as error:
            LOG.error("request_id=%s error_type=%s", request_id, type(error).__name__)
            if span:
                span.update(level="ERROR", status_message=type(error).__name__)
            return JSONResponse(status_code=503, content={
                "status": "unavailable", "request_id": request_id,
                "answer": "Поиск временно недоступен. Повторите запрос позже или обратитесь в HR.",
            })
        finish(span, {"status": result["status"], "attempts": result["attempts"],
                      "source_ids": [c["id"] for c in result["citations"]]})
        if span:
            trace_id = span.trace_id
        else:
            trace_id = None
    return {"request_id": request_id, "trace_id": trace_id, **result}


@app.post("/v1/hr")
def calculate(body: HrRequest):
    with observe("hr-calculation") as span:
        result = handle(body.request)
        finish(span, {"status": result["status"]})
    return result


@app.post("/v1/hr/draft")
def draft(body: HrRequest):
    with observe("hr-draft") as span:
        result = handle({**body.request, "document": True})
        prepared = result.get("draft")
        finish(span, {"draft_ready": bool(prepared)})
        if not prepared:
            return JSONResponse(status_code=422, content={
                "status": "needs_review", "detail": result.get("message") or result.get("notes")
            })
        output = io.BytesIO()
        document = Document()
        for line in prepared["lines"][:3]:
            document.add_paragraph(line)
        document.add_heading(prepared["title"], level=1)
        for line in prepared["lines"][3:]:
            document.add_paragraph(line)
        document.add_paragraph("Дата ____________     Подпись ____________")
        document.save(output)
        output.seek(0)
        return StreamingResponse(output, headers={"Content-Disposition": "attachment; filename=hr-draft.docx"},
                                 media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
