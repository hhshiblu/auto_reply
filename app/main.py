from collections import deque
import hashlib
import hmac
import logging
import os
from typing import Any

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Query, Request, Response

from app.agent import auto_reply_agent
from app.config import settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="FB Page LangGraph Auto-Reply", version="1.0.0")

# Bounded in-memory cache to avoid double-replying if Meta retries a webhook.
_seen_comments: deque[str] = deque(maxlen=1000)
_seen_set: set[str] = set()


def _mark_seen(comment_id: str) -> bool:
    """Return True if comment_id is new; False if already seen."""
    if not comment_id or comment_id in _seen_set:
        return False
    if len(_seen_comments) == _seen_comments.maxlen:
        oldest = _seen_comments.popleft()
        _seen_set.discard(oldest)
    _seen_comments.append(comment_id)
    _seen_set.add(comment_id)
    return True


def _verify_signature(body: bytes, signature_header: str | None) -> bool:
    """Verify Meta X-Hub-Signature-256 header when FB_APP_SECRET is configured."""
    if not settings.fb_app_secret:
        return True
    if not signature_header or not signature_header.startswith("sha256="):
        return False
    expected = hmac.new(
        settings.fb_app_secret.encode("utf-8"),
        body,
        hashlib.sha256,
    ).hexdigest()
    received = signature_header.removeprefix("sha256=")
    return hmac.compare_digest(expected, received)


async def _process_comment_event(value: dict[str, Any]) -> None:
    """Run the LangGraph auto-reply agent in the background for a single comment."""
    comment_id = str(value.get("comment_id", ""))
    if not _mark_seen(comment_id):
        logger.info("Skipping duplicate or missing comment_id=%s", comment_id)
        return

    sender = value.get("from") or {}
    initial_state = {
        "comment_id": comment_id,
        "post_id": str(value.get("post_id", "")),
        "parent_id": str(value.get("parent_id", "")),
        "sender_id": str(sender.get("id", "")),
        "sender_name": str(sender.get("name", "")),
        "comment_text": str(value.get("message", "")),
        "is_page_mentioned": False,
        "post_context": "",
        "parent_comment_text": "",
        "intent": "",
        "reaction_type": "NONE",
        "should_reply": False,
        "should_react": False,
        "skip_reason": "",
        "reply_text": "",
        "reply_sent": False,
        "reply_id": "",
    }

    try:
        result = await auto_reply_agent.ainvoke(initial_state)
        if result.get("reply_sent"):
            reply_id = str(result.get("reply_id", ""))
            if reply_id:
                _mark_seen(reply_id)
            logger.info("Replied to comment %s: %s", comment_id, result.get("reply_text"))
        else:
            logger.info("Skipped comment %s: %s", comment_id, result.get("skip_reason") or "not sent")
    except Exception:
        logger.exception("Error processing comment %s", comment_id)


@app.get("/health")
async def health() -> dict[str, str]:
    """Health check endpoint for hosting providers and uptime monitors."""
    return {"status": "ok"}


@app.get("/webhook")
async def verify_webhook(
    hub_mode: str = Query(default="", alias="hub.mode"),
    hub_verify_token: str = Query(default="", alias="hub.verify_token"),
    hub_challenge: str = Query(default="", alias="hub.challenge"),
) -> Response:
    """Handle Meta Webhook verification challenge."""
    if hub_mode == "subscribe" and hub_verify_token == settings.fb_verify_token:
        logger.info("Webhook verified successfully.")
        return Response(content=hub_challenge, media_type="text/plain")
    raise HTTPException(status_code=403, detail="Verification token mismatch")


async def _dispatch_comment(background_tasks: BackgroundTasks, value: dict[str, Any]) -> None:
    """Await directly on Vercel serverless (no post-response background worker); use BackgroundTasks elsewhere."""
    if os.getenv("VERCEL"):
        await _process_comment_event(value)
    else:
        background_tasks.add_task(_process_comment_event, value)


@app.post("/webhook")
async def receive_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_hub_signature_256: str | None = Header(default=None),
) -> dict[str, str]:
    """Receive Meta Page feed/mention webhook events and dispatch background replies."""
    raw_body = await request.body()
    if not _verify_signature(raw_body, x_hub_signature_256):
        raise HTTPException(status_code=403, detail="Invalid webhook signature")

    payload = await request.json()
    logger.info("Incoming webhook payload: %s", payload)
    if payload.get("object") != "page":
        return {"status": "ignored"}

    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            field = change.get("field")
            value = change.get("value") or {}
            item = value.get("item")
            verb = value.get("verb")

            # Handle new comments on page posts (including replies & @mentions in comments)
            if field == "feed" and item == "comment" and verb == "add":
                await _dispatch_comment(background_tasks, value)
            # Handle direct page mentions if subscribed to the 'mention' field
            elif field == "mention" and value.get("comment_id"):
                await _dispatch_comment(background_tasks, value)

    return {"status": "ok"}
