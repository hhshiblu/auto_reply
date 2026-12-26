# Facebook Page Auto-Reply Agent (LangGraph + FastAPI)

A lightweight, backend-only agentic system that automatically replies to new comments on your Facebook Page posts—and replies with full thread/post context when someone mentions your Page.

## How It Works

1. **FastAPI Webhook (`POST /webhook`)** receives real-time `feed` / `mention` events from Meta and immediately returns `200 OK`, dispatching processing to a background task.
2. **LangGraph Workflow (`app/agent.py`)**:
   - **Guardrail Node**: Ignores comments from your own Page (prevents infinite reply loops), empty comments, and pure friend-tag comments (`@Friend`) unless your Page is mentioned.
   - **Fetch Context Node**: Fetches the post's caption/message, parent comment (if it's a nested reply), and `message_tags` from the Meta Graph API.
   - **Generate Reply Node**: Uses Gemini via LangChain to generate a concise, natural reply in Bengali, Banglish, or English matching the user's language and post/thread context.
   - **Post Reply Node**: Posts the reply to `POST /{comment_id}/comments`.

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Fill in `.env` with:
- `FB_PAGE_ID` and `FB_PAGE_NAME`
- `FB_PAGE_ACCESS_TOKEN` (long-lived Page Access Token with `pages_read_engagement`, `pages_manage_engagement`, `pages_read_user_content`)
- `FB_VERIFY_TOKEN` (any secret string you choose)
- `GOOGLE_API_KEY` (from Google AI Studio)

Run locally:

```bash
uvicorn app.main:app --reload --port 8000
```

Expose locally for Meta Webhook testing with ngrok:

```bash
ngrok http 8000
```

## Meta Webhook Setup

1. Go to **Meta for Developers** → your Business App → **Webhooks**.
2. Select **Page** and click **Subscribe to this object**.
3. Callback URL: `https://<your-domain>/webhook`
4. Verify Token: same as `FB_VERIFY_TOKEN` in `.env`.
5. Subscribe to **`feed`** (and optionally **`mention`**).

> **Note:** In Development Mode, only app admins/testers can trigger webhooks. To reply to public users, submit for App Review and switch to **Live Mode**.

## Free Hosting Options

- **Render (Free Web Service):** Build command `pip install -r requirements.txt`, Start command `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
- **Hugging Face Spaces (Docker):** Create a Space with a simple Python Dockerfile running `uvicorn app.main:app --host 0.0.0.0 --port 7860`.
