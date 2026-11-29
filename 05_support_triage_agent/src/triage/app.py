"""FastAPI service: a Zendesk-style webhook in, a review queue and metrics out.
Run: uvicorn triage.app:app --port 8002   (from src/). Demo uses the offline TF-IDF backend.
"""
import hmac
import os

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from .data import make_tickets
from .model import TfidfLRBackend
from .pipeline import Triage

app = FastAPI(title="Support triage agent (synthetic demo)", docs_url=None, redoc_url=None)
_train = make_tickets(1200, seed=0)
engine = Triage(TfidfLRBackend().fit([t["text"] for t in _train], [t["label"] for t in _train]))
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET", "dev-secret")


class Ticket(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    text: str = Field(max_length=8000)


def _auth(secret):
    if not secret or not hmac.compare_digest(secret, WEBHOOK_SECRET):
        raise HTTPException(401, "bad webhook secret")


@app.post("/webhook/ticket")
def ticket(t: Ticket, x_webhook_secret: str = Header(default="")):
    _auth(x_webhook_secret)
    return engine.handle(t.id, t.text)


@app.get("/review-queue")
def queue(x_webhook_secret: str = Header(default="")):
    _auth(x_webhook_secret)
    return sorted(engine.queue.values(), key=lambda r: r.get("priority") != "high")


@app.post("/review/{ticket_id}/approve")
def approve(ticket_id: str, reviewer: str, x_webhook_secret: str = Header(default="")):
    _auth(x_webhook_secret)
    out = engine.approve(ticket_id, reviewer)
    if out is None:
        raise HTTPException(404, "not in review queue")
    return out


@app.get("/metrics")
def metrics():
    return engine.metrics()
