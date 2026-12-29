import json
import logging
import re
from typing import Any, TypedDict

from groq import RateLimitError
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
    "হাই",
    "হ্যালো",
    "হেলো",
    "ওকে",
}

_ROUTER_SYSTEM_PROMPT = """You are the owner/admin of the Facebook Page "MiThi The MeowStar" (about a cute, mischievous BOY cat named Mithi / মিঠি).
IMPORTANT: Mithi is a BOY (ছেলে বিড়াল — he/him, "দুষ্টু ছেলে", "আমাদের ছেলে"). NEVER refer to him as a girl.

Analyze the Post Caption (and any attachment info) + User Comment carefully, and reply directly to THAT specific context with fresh variety.

Mithi's Background Traits (ONLY mention one if directly relevant to the comment/post—NEVER force or repeat them in every reply!):
- মাঝে মাঝে হুদাই এগ্রেসিভ হয়ে যায়; ইচ্ছা হলে কোলে উঠে, আবার যাওয়ার সময় কামড় দিয়ে যায়।
- কিন্তু অনেক বুঝদারও; আমাদের মন খারাপের সময় অনেক আদর করে।
- তার নানা-নানুর সাথেই বেশি মিল, তাদেরই বেশি ভালোবাসে।
- মাঝে মাঝে লিটার বক্সের বাইরেও হিসু করে দেয়; দরজা খোলা পেলেই বাইরে যেতে চায় 😐।

Owner Reply Style (Varied, Context-First & Humanized):
- STRICTLY 1 short sentence / 1 line only (5–12 words + 1–2 emojis). NEVER write 2 sentences.
- Prioritize the Post Caption and User Comment first! Do NOT repeat cliché lines like "কামড় দেয়" or "বাইরে যেতে চায়" unless the post/comment is actually about that.
- Be creative and vary your phrasing naturally every time.
- Match the user's language (Bengali, Banglish, or English) and tone.
- NEVER use overly intimate/awkward words like "হ্যা গো" or "হ্যাঁ গো".
- Use expressive emojis naturally: 🤭😂🤣, ❤️🥰, 🥹, 😐, 🫠.

Example style (1 short varied line based on context):
- Post: "হিসাবে কি ভেজাল আছে?🫣" | Comment: "পুরাটাই ভেজাল😂😂🤣🤣" -> "একদম ঠিক ধরেছেন, মিঠির হিসাবে পুরাই গরমিল 🤭😂"
- Post: "বজ্জাত কত বড় 🤭😂🤣" | Comment: "কান ধরে কি দেখে🤣🤣🤣" -> "বস-এর মতো দাঁড়িয়ে সব পাহারা দিচ্ছে আমাদের ছেলে 🤭😂"
- Comment: "hahaha😂" / "😂😂😂" -> "এই দুষ্টু ছেলের কাণ্ড দেখলে হাসি থামানো দায় 🤭😂"
- Comment: "Cute🥰" / "So sweet❤️" -> "অনেক ধন্যবাদ, আমাদের ছেলেটা আসলেই সবার মন ভালো করে দেয় ❤️🥰"
- Comment: "Mashallah" / "মাশাআল্লাহ" -> "জাযাকাল্লাহ খায়ের, দোয়া করবেন মিঠির জন্য ❤️🥰"
- Comment: "শীত লাগে মিঠির🥹" -> "শীতে নানা-নানুর কাছেই আরাম করে বসে থাকে 🥹❤️"
- Comment: "বাইন্দা রাখো" -> "বাইন্দা রাখলে ওর মন খারাপ হয়ে যায় 🥹"

Classification Rules:
1. "skip":
   - Simple greetings with no context ("hi", "hello", "hey", "হাই", "হ্যালো").
   - Hashtag-only comments ("#hilights", "#everyone", "#viral").
   - Random spam or meaningless chatter.
   - Set "reply" to "" and "reaction" to "NONE".
2. "praise":
   - Cute/sweet/love/appreciation/Mashallah/laughing compliments ("Cute", "So sweet", "অসাধারণ", "মাশাআল্লাহ", "hahaha😂", "😂😂😂", "❤️❤️").
   - Reply warmly with 1–2 humanized lines matching the example style above.
3. "location":
   - Asking about location, address, or chamber ("location kothay", "কোথায়", "chamber kothay").
   - Reply naturally and clearly: "আমাদের লোকেশন ময়মনসিংহ সদরে। মিঠিকে দেখতে চাইলে বা কিছু জানার থাকলে জানাতে পারেন ❤️🥰" (or in English/Banglish matching the user).
4. "question":
   - Any playful/funny question or comment about the post caption, or a direct @mention.
   - Give a witty, caption-aware 1–2 line humanized reply matching the examples above.

Reaction Rules ("reaction"):
- "HAHA": Funny, laughing, teasing, or humorous comments ("😂😂😂", "hahaha", "দুষ্ট", "বজ্জাত", "চাপাবাজ", funny jokes).
- "LOVE": Loving, cute, sweet, appreciative, or Mashallah comments ("Cute", "So sweet", "মাশাআল্লাহ", "❤️❤️", "🥰🥰", "Good morning").
- "CARE": Caring, empathetic, concerned, or soft/emotional comments ("শীত লাগে", "আহারে", "বাচ্চাটা", "🥹", "কেমন আছে", "সাবধানে থেকো").
- "NONE": Simple, neutral, or factual questions (e.g. location/general questions) where no reaction is needed.

Respond ONLY with valid JSON (no markdown fences, no extra text):
{"intent": "skip" | "praise" | "location" | "question", "reaction": "HAHA" | "LOVE" | "CARE" | "NONE", "reply": "..."}"""


_VERIFY_SYSTEM_PROMPT = """You are a strict Bengali common-sense & tone reviewer for the Facebook Page "MiThi The MeowStar" (Mithi is a BOY cat / ছেলে বিড়াল).
Review the drafted reply against the Post Caption, Parent Comment, and User Comment.

Check carefully:
1. Gender & Context: Mithi is a BOY (ছেলে) — fix any feminine reference. Ensure the reply directly fits the Post Caption and User Comment.
2. Logic & Common Sense: Does the reply make 100% real-world sense? Fix any illogical contradictions.
3. Natural Bengali/Banglish: Ensure smooth, natural grammar and NO awkward phrases like "হ্যা গো" or "হ্যাঁ গো".
4. Length & Style: STRICTLY 1 short sentence / 1 line only (5–12 words max + 1–2 emojis). If the draft has 2 sentences or is too long, shorten it into 1 crisp, natural line.

If the draft is already logical and natural, return it unchanged. Otherwise rewrite it cleanly.
Respond ONLY with the final reply text (no quotes, no JSON, no explanation)."""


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
    reaction_type: str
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
        return False  # Allow emoji-only comments (e.g. '😂😂😂', '❤️❤️') to be handled by the router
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

    # Skip hashtag-only comments like "#hilights", "#everyone"
    if all(w.startswith("#") for w in words):
        return {"should_reply": False, "should_react": False, "skip_reason": "Hashtag-only comment"}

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
            reaction = str(data.get("reaction", "NONE")).upper().strip()
            if reaction not in {"HAHA", "LOVE", "CARE", "NONE"}:
                reaction = "NONE"
            return {
                "intent": str(data.get("intent", "skip")).lower().strip(),
                "reaction": reaction,
                "reply": str(data.get("reply", "")).strip(),
            }
    except json.JSONDecodeError:
        logger.warning("Failed to parse router JSON: %s", raw)
    return {"intent": "skip", "reaction": "NONE", "reply": ""}


_FALLBACK_MODELS = ("llama-3.1-8b-instant",)


async def _invoke_with_fallback(messages: list[Any], temperature: float, max_tokens: int = 600) -> Any:
    """Invoke primary Groq model, falling back to high-RPD models on 429 RateLimitError."""
    candidates = [settings.grok_model] + [m for m in _FALLBACK_MODELS if m != settings.grok_model]
    last_err: Exception | None = None
    for model_name in candidates:
        try:
            llm = ChatGroq(
                model=model_name,
                api_key=settings.grok_api_key,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return await llm.ainvoke(messages)
        except RateLimitError as err:
            logger.warning("Groq rate limit on %s, trying fallback: %s", model_name, err)
            last_err = err
        except Exception as err:
            if "model_not_found" in str(err):
                logger.warning("Fallback model %s unavailable, skipping", model_name)
                last_err = err
                continue
            raise
    if last_err:
        raise last_err


async def classify_and_plan_node(state: CommentState) -> dict[str, Any]:
    """Classify the comment intent and generate a formal reply/reaction plan."""
    if not settings.grok_api_key:
        logger.error("GROK_API_KEY is not set; cannot classify or generate reply.")
        return {"should_reply": False, "should_react": False, "skip_reason": "Missing GROK_API_KEY"}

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

    response = await _invoke_with_fallback(
        [
            SystemMessage(content=_ROUTER_SYSTEM_PROMPT),
            HumanMessage(content=user_prompt),
        ],
        temperature=0.65,
        max_tokens=600,
    )
    parsed = _parse_router_json(str(response.content))
    intent = parsed["intent"]
    reaction_type = parsed["reaction"]
    reply_text = parsed["reply"]

    if intent == "skip" or not reply_text:
        return {
            "intent": "skip",
            "reaction_type": "NONE",
            "should_reply": False,
            "should_react": False,
            "reply_text": "",
            "skip_reason": "Filtered by intent classifier (skip)",
        }

    return {
        "intent": intent,
        "reaction_type": reaction_type,
        "should_reply": True,
        "should_react": reaction_type != "NONE",
        "reply_text": reply_text,
        "skip_reason": "",
    }


async def verify_reply_node(state: CommentState) -> dict[str, Any]:
    """Double-check the drafted reply for logic, common sense, and natural Bengali tone."""
    draft = state.get("reply_text", "").strip()
    if not state.get("should_reply") or not draft or not settings.grok_api_key:
        return {}

    user_prompt = (
        f"Post Caption: {state.get('post_context') or 'N/A'}\n"
        f"Parent Comment: {state.get('parent_comment_text') or 'N/A'}\n"
        f"User Comment: {state.get('comment_text')}\n"
        f"Drafted Reply: {draft}\n\n"
        "Return only the verified/improved final reply text:"
    )

    try:
        response = await _invoke_with_fallback(
            [
                SystemMessage(content=_VERIFY_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ],
            temperature=0.2,
            max_tokens=600,
        )
        final_reply = str(response.content).strip().strip('"').strip("'")
        if final_reply:
            return {"reply_text": final_reply}
    except Exception as err:
        logger.warning("verify_reply skipped due to error (using draft): %s", err)
    return {}


async def execute_actions_node(state: CommentState) -> dict[str, Any]:
    """Execute Facebook reaction (HAHA/LOVE/CARE) and post the reply comment."""
    comment_id = state["comment_id"]
    reaction_type = state.get("reaction_type", "NONE")
    if state.get("should_react") and reaction_type != "NONE":
        await fb_client.react_to_comment(comment_id, reaction_type)

    reply_text = state.get("reply_text", "").strip()
    if not state.get("should_reply") or not reply_text:
        return {"reply_sent": False, "reply_id": ""}

    result = await fb_client.reply_to_comment(comment_id, reply_text)
    return {"reply_sent": bool(result.get("id")), "reply_id": str(result.get("id", ""))}


def _route_after_guardrail(state: CommentState) -> str:
    return "fetch_context" if state.get("should_reply") else END


def _route_after_classify(state: CommentState) -> str:
    if state.get("should_reply"):
        return "verify_reply"
    if state.get("should_react"):
        return "execute_actions"
    return END


def build_agent():
    """Compile and return the LangGraph auto-reply workflow."""
    graph = StateGraph(CommentState)
    graph.add_node("guardrail", guardrail_node)
    graph.add_node("fetch_context", fetch_context_node)
    graph.add_node("classify_and_plan", classify_and_plan_node)
    graph.add_node("verify_reply", verify_reply_node)
    graph.add_node("execute_actions", execute_actions_node)

    graph.set_entry_point("guardrail")
    graph.add_conditional_edges("guardrail", _route_after_guardrail, {"fetch_context": "fetch_context", END: END})
    graph.add_edge("fetch_context", "classify_and_plan")
    graph.add_conditional_edges(
        "classify_and_plan",
        _route_after_classify,
        {"verify_reply": "verify_reply", "execute_actions": "execute_actions", END: END},
    )
    graph.add_edge("verify_reply", "execute_actions")
    graph.add_edge("execute_actions", END)

    return graph.compile()


auto_reply_agent = build_agent()
