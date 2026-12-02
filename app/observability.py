import logging
import os
from contextlib import contextmanager
from functools import lru_cache
from time import perf_counter

from app.config import CAPTURE

LOG = logging.getLogger("uvicorn.error").getChild("hr.pipeline")


@lru_cache
def client():
    if not all(os.getenv(key) for key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")):
        return None
    from langfuse import get_client

    return get_client()


@contextmanager
def observe(name, *, kind="span", data=None, model=None):
    start = perf_counter()
    tracer = client()
    try:
        if tracer is None:
            yield None
        else:
            parameters = {"name": name, "as_type": kind, "input": data}
            if model:
                parameters["model"] = model
            with tracer.start_as_current_observation(**parameters) as observation:
                yield observation
    finally:
        LOG.info("%s latency_ms=%.1f", name, (perf_counter() - start) * 1000)


def generation_input(system, payload):
    return {"system": system, "payload": payload} if CAPTURE else {"system": system}


def finish(observation, output):
    if observation:
        observation.update(output=output)
