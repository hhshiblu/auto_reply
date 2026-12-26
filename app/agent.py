import json
import logging
import re
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from app.config import settings
from app.fb_client import fb_client

logger = logging.getLogger(__name__)

_CASUAL_GREETINGS = {
    "hi",
    "hii",
    "hiii",
    "hello",
    "helo",
    "hlo",
    "hlw",
    "hey",
    "hy",
    "ok",
    "okay",
    "haha",
    "hahaha",
    "lol",
    "হাই",
    "হ্যালো",
    "হেলো",
    "ওকে",
    "হাহা",
}

_ROUTER_SYSTEM_PROMPT = """You are a selective, formal social media assistant for a Facebook Page.
Classify each comment and decide whether to reply or skip. Do NOT reply to every comment.

Rules:
1. "skip":
   - Simple greetings with no question (e.g. "hi", "hello", "hey", "হাই", "হ্যালো", "আসসালামু আলাইকুম", "salam").
   - Casual reactions or filler (e.g. "haha", "ok", "hmm", emojis only, random banter, spam).
   - Set "reply" to "".
2. "praise":
   - Compliments, praise, or appreciation for the post, work, or Page (e.g. "অসাধারণ", "দারুণ", "খুব সুন্দর", "nice", "great job", "mashallah", "best").
   - Write a polite, formal thank-you reply appreciating their kind words (in the same language as the comment: Bengali, Banglish, or English).
3. "location":
   - Asking about location, address, or chamber (e.g. "location kothay", "chamber kothay", "ঠিকানা কোথায়", "কোথায় বসেন", "where is your chamber").
   - Write a polite, formal reply clearly stating that the location/chamber is in Mymensingh (ময়মনসিংহ) (in the same language as the comment).
4. "question":
   - A genuine question, inquiry, or meaningful @mention of the Page that needs an answer.
   - Write a concise, polite, formal reply (1-3 sentences) based on the post/thread context. If you don't know specific details, politely ask them to message the Page inbox.

Respond ONLY with valid JSON (no markdown fences, no extra text):
{"intent": "skip" | "praise" | "location" | "question", "reply": "..."}"""


class CommentState(TypedDict):
    """State passed between LangGraph nodes for processing a Facebook comment."""

    comment_id: str
    post_id: str
    parent_id: str
    sender_id: str
    sender_name: str
    comment_text: str
    is_page_mentioned: bool
    post_context: str
    parent_comment_text: str
    intent: str
    should_reply: bool
    should_react: bool
    skip_reason: str
    reply_text: str
    reply_sent: bool
    reply_id: str


def _mentions_page(text: str, message_tags: list[dict[str, Any]] | None = None) -> bool:
    """Return True if the comment explicitly tags or mentions our Facebook Page."""
    if message_tags and settings.fb_page_id:
        for tag in message_tags:
            if str(tag.get("id", "")) == settings.fb_page_id:
                return True
    if settings.fb_page_name and settings.fb_page_name.lower() in text.lower():
        return True
    return False


def _is_casual_greeting(text: str) -> bool:
    """Return True if text is just a casual greeting/filler like 'hi' or 'hello'."""
    cleaned = re.sub(r"[^\w\u0980-\u09FF\s]", "", text.lower()).strip()
    if not cleaned:
        return True  # Emoji/punctuation-only comment
    return cleaned in _CASUAL_GREETINGS


async def guardrail_node(state: CommentState) -> dict[str, Any]:
    """Filter out own-page comments, empty comments, pure friend-tags, and simple greetings."""
    sender_id = state.get("sender_id", "").strip()
    sender_name = state.get("sender_name", "").strip()
    text = (state.get("comment_text") or "").strip()

    if settings.fb_page_id and sender_id == settings.fb_page_id:
        return {"should_reply": False, "should_react": False, "skip_reason": "Own page comment (ID match)"}

    if settings.fb_page_name and sender_name.lower() == settings.fb_page_name.strip().lower():
        return {"should_reply": False, "should_react": False, "skip_reason": "Own page comment (name match)"}

    if not text:
        return {"should_reply": False, "should_react": False, "skip_reason": "Empty comment"}

    mentioned = state.get("is_page_mentioned", False) or _mentions_page(text)

    # Skip pure friend-tag comments like "@Rahim" unless the page itself is mentioned.
    words = text.split()
    if not mentioned and len(words) <= 2 and all(w.startswith("@") for w in words):
        return {"should_reply": False, "should_react": False, "skip_reason": "Pure friend-tag comment"}

    # Skip simple greetings like "hi", "hello", "হ্যালো", or emoji-only comments.
    if _is_casual_greeting(text):
        return {"should_reply": False, "should_react": False, "skip_reason": "Casual greeting or emoji-only"}

    return {"should_reply": True, "is_page_mentioned": mentioned, "skip_reason": ""}


async def fetch_context_node(state: CommentState) -> dict[str, Any]:
    """Fetch post caption, parent comment context, and mention tags from Graph API."""
    post_context = await fb_client.get_post_context(state.get("post_id", ""))
    details = await fb_client.get_comment_details(state.get("comment_id", ""))

    parent_comment_text = ""
    parent = details.get("parent")
    if isinstance(parent, dict):
        parent_msg = parent.get("message", "")
        parent_from = (parent.get("from") or {}).get("name", "Someone")
        if parent_msg:
            parent_comment_text = f"{parent_from}: {parent_msg}"

    is_mentioned = state.get("is_page_mentioned", False) or _mentions_page(
        state.get("comment_text", ""),
        details.get("message_tags"),
    )

    return {
        "post_context": post_context,
        "parent_comment_text": parent_comment_text,
        "is_page_mentioned": is_mentioned,
    }


def _parse_router_json(raw: str) -> dict[str, str]:
    """Parse JSON from LLM output, stripping optional markdown code fences."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return {
                "intent": str(data.get("intent", "skip")).lower().strip(),
                "reply": str(data.get("reply", "")).strip(),
            }
    except json.JSONDecodeError:
        logger.warning("Failed to parse router JSON: %s", raw)
    return {"intent": "skip", "reply": ""}


async def classify_and_plan_node(state: CommentState) -> dict[str, Any]:
    """Classify the comment intent and generate a formal reply/reaction plan."""
    if not settings.grok_api_key:
        logger.error("GROK_API_KEY is not set; cannot classify or generate reply.")
        return {"should_reply": False, "should_react": False, "skip_reason": "Missing GROK_API_KEY"}

    llm = ChatGroq(
        model=settings.grok_model,
        api_key=settings.grok_api_key,
        temperature=0.3,
    )

    context_parts = []
    if state.get("post_context"):
        context_parts.append(f"Post Caption:\n{state['post_context']}")
    if state.get("parent_comment_text"):
        context_parts.append(f"Parent Comment Being Replied To:\n{state['parent_comment_text']}")
    if state.get("is_page_mentioned"):
        context_parts.append("Note: The user directly mentioned/tagged our Page in this comment.")

    context_block = "\n\n".join(context_parts) if context_parts else "No post caption available."
    sender = state.get("sender_name") or "User"

    user_prompt = (
        f"Page Persona: {settings.page_system_prompt}\n\n"
        f"{context_block}\n\n"
        f"New Comment from {sender}:\n{state['comment_text']}"
    )

    response = await llm.ainvoke(
        [
            SystemMessage(content=_ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ]
    )
    parsed = _parse_router_json(str(response.content))
    intent = parsed["intent"]
    reply_text = parsed["reply"]

    if intent == "skip" or not reply_text:
        return {
            "intent": "skip",
            "should_reply": False,
            "should_react": False,
            "reply_text": "",
            "skip_reason": "Filtered by intent classifier (skip)",
        }

    return {
        "intent": intent,
        "should_reply": True,
        "should_react": intent == "praise",
        "reply_text": reply_text,
        "skip_reason": "",
    }


async def execute_actions_node(state: CommentState) -> dict[str, Any]:
    """Execute Facebook reaction (for praise) and post the reply comment."""
    comment_id = state["comment_id"]
    if state.get("should_react"):
        await fb_client.react_to_comment(comment_id, "LOVE")

    reply_text = state.get("reply_text", "").strip()
    if not state.get("should_reply") or not reply_text:
        return {"reply_sent": False, "reply_id": ""}

    result = await fb_client.reply_to_comment(comment_id, reply_text)
    return {"reply_sent": bool(result.get("id")), "reply_id": str(result.get("id", ""))}


def _route_after_guardrail(state: CommentState) -> str:
    return "fetch_context" if state.get("should_reply") else END


def _route_after_classify(state: CommentState) -> str:
    return "execute_actions" if (state.get("should_reply") or state.get("should_react")) else END


def build_agent():
    """Compile and return the LangGraph auto-reply workflow."""
    graph = StateGraph(CommentState)
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("fetch_context", fetch_context_node)
    graph.add_node("classify_and_plan", classify_and_plan_node)
    graph.add_node("execute_actions", execute_actions_node)

    graph.set_entry_point("guardrail")
    graph.add_conditional_edges("guardrail", _route_after_guardrail, {"fetch_context": "fetch_context", END: END})
    graph.add_edge("fetch_context", "classify_and_plan")
    graph.add_conditional_edges("classify_and_plan", _route_after_classify, {"execute_actions": "execute_actions", END: END})
    graph.add_edge("execute_actions", END)

    return graph.compile()


auto_reply_agent = build_agent()
