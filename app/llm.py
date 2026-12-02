import httpx
from pydantic import BaseModel, ValidationError

from app.config import CAPTURE, MODEL, OLLAMA_URL
from app.observability import finish, generation_input, observe


class ModelFailure(RuntimeError):
    pass


class Ollama:
    def __init__(self):
        self.http = httpx.Client(timeout=180, trust_env=False)

    def structured(self, stage, schema: type[BaseModel], system, payload):
        with observe(stage, kind="generation", data=generation_input(system, payload), model=MODEL) as span:
            try:
                response = self.http.post(
                    OLLAMA_URL + "/api/chat",
                    json={
                        "model": MODEL, "stream": False, "think": False,
                        "options": {"temperature": 0, "num_predict": 384, "num_ctx": 3072},
                        "format": schema.model_json_schema(),
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": payload},
                        ],
                    },
                )
                response.raise_for_status()
                result = schema.model_validate_json(response.json()["message"]["content"])
                finish(span, result.model_dump() if CAPTURE else {"parsed": True})
                return result
            except (httpx.HTTPError, ValidationError, KeyError, ValueError) as error:
                if span:
                    span.update(level="ERROR", status_message=type(error).__name__)
                raise ModelFailure(stage) from error
