import logging
from typing import Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph

from app.config import settings
from app.fb_client import fb_client

logger = logging.getLogger(__name__)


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
    should_reply: bool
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


async def guardrail_node(state: CommentState) -> dict[str, Any]:
    """Filter out own-page comments, empty comments, and pure friend-tag comments."""
    sender_id = state.get("sender_id", "").strip()
    sender_name = state.get("sender_name", "").strip()
    text = (state.get("comment_text") or "").strip()

    if settings.fb_page_id and sender_id == settings.fb_page_id:
        return {"should_reply": False, "skip_reason": "Comment is from our own page (ID match)"}

    if settings.fb_page_name and sender_name.lower() == settings.fb_page_name.strip().lower():
        return {"should_reply": False, "skip_reason": "Comment is from our own page (name match)"}

    if not text:
        return {"should_reply": False, "skip_reason": "Empty comment"}

    mentioned = state.get("is_page_mentioned", False) or _mentions_page(text)

    # Skip pure friend-tag comments like "@Rahim" or "@Rahim @Karim" unless the page itself is mentioned.
    words = text.split()
    if not mentioned and len(words) <= 2 and all(w.startswith("@") for w in words):
        return {"should_reply": False, "skip_reason": "Pure friend-tag comment"}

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


async def generate_reply_node(state: CommentState) -> dict[str, Any]:
    """Use Groq via LangChain to generate a context-aware reply."""
    if not settings.grok_api_key:
        logger.error("GROK_API_KEY is not set; cannot generate reply.")
        return {"reply_text": "", "should_reply": False, "skip_reason": "Missing GROK_API_KEY"}

    llm = ChatGroq(
        model=settings.grok_model,
        api_key=settings.grok_api_key,
        temperature=0.4,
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
        f"{context_block}\n\n"
        f"New Comment from {sender}:\n{state['comment_text']}\n\n"
        "Write only the reply text to post on Facebook (no quotes or extra labels)."
    )

    response = await llm.ainvoke(
        [
            SystemMessage(content=settings.page_system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    reply_text = str(response.content).strip()
    return {"reply_text": reply_text}


async def post_reply_node(state: CommentState) -> dict[str, Any]:
    """Post the generated reply back to Facebook."""
    reply_text = state.get("reply_text", "").strip()
    if not reply_text:
        return {"reply_sent": False}

    result = await fb_client.reply_to_comment(state["comment_id"], reply_text)
    return {"reply_sent": bool(result.get("id")), "reply_id": str(result.get("id", ""))}


def _route_after_guardrail(state: CommentState) -> str:
    return "fetch_context" if state.get("should_reply") else END


def build_agent():
    """Compile and return the LangGraph auto-reply workflow."""
    graph = StateGraph(CommentState)
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("fetch_context", fetch_context_node)
    graph.add_node("generate_reply", generate_reply_node)
    graph.add_node("post_reply", post_reply_node)

    graph.set_entry_point("guardrail")
    graph.add_conditional_edges("guardrail", _route_after_guardrail, {"fetch_context": "fetch_context", END: END})
    graph.add_edge("fetch_context", "generate_reply")
    graph.add_edge("generate_reply", "post_reply")
    graph.add_edge("post_reply", END)

    return graph.compile()


auto_reply_agent = build_agent()
