import logging
from typing import Any

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


class FacebookGraphClient:
    """Async client for interacting with the Meta Facebook Graph API."""

    def __init__(self) -> None:
        self.base_url = f"https://graph.facebook.com/{settings.fb_graph_api_version}"

    def _auth_params(self) -> dict[str, str]:
        return {"access_token": settings.fb_page_access_token}

    async def get_post_context(self, post_id: str) -> str:
        """Fetch the caption/message or story text of a Facebook post."""
        if not post_id or not settings.fb_page_access_token:
            return ""
        url = f"{self.base_url}/{post_id}"
        params = {**self._auth_params(), "fields": "message,story"}
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, params=params)
            if resp.status_code != 200:
                logger.warning("Failed to fetch post %s: %s %s", post_id, resp.status_code, resp.text)
                return ""
            data = resp.json()
            return data.get("message") or data.get("story") or ""

    async def get_comment_details(self, comment_id: str) -> dict[str, Any]:
        """Fetch comment message, sender, parent comment, and mention tags."""
        if not comment_id or not settings.fb_page_access_token:
            return {}
        url = f"{self.base_url}/{comment_id}"
        params = {
            **self._auth_params(),
            "fields": "message,from,parent{id,message,from},message_tags",
        }
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(url, params=params)
            if resp.status_code != 200:
                logger.warning("Failed to fetch comment %s: %s %s", comment_id, resp.status_code, resp.text)
                return {}
            return resp.json()

    async def reply_to_comment(self, comment_id: str, message: str) -> dict[str, Any]:
        """Post a reply to a specific Facebook comment."""
        if not comment_id or not message or not settings.fb_page_access_token:
            return {}
        url = f"{self.base_url}/{comment_id}/comments"
        params = self._auth_params()
        payload = {"message": message}
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, params=params, json=payload)
            if resp.status_code not in (200, 201):
                logger.error("Failed to reply to comment %s: %s %s", comment_id, resp.status_code, resp.text)
                return {}
            data = resp.json()
            logger.info("Successfully replied to comment %s -> reply_id=%s", comment_id, data.get("id"))
            return data

    async def react_to_comment(self, comment_id: str, reaction_type: str = "LOVE") -> bool:
        """Add a reaction (HAHA, LOVE, CARE) to a Facebook comment, falling back to /likes if needed."""
        if not comment_id or not settings.fb_page_access_token or reaction_type == "NONE":
            return False
        params = {**self._auth_params(), "type": reaction_type}
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(f"{self.base_url}/{comment_id}/reactions", params=params)
            if resp.status_code in (200, 201):
                logger.info("Reacted (%s) to comment %s", reaction_type, comment_id)
                return True
            logger.info("Comment /reactions (%s) returned %s %s; trying /likes fallback", reaction_type, resp.status_code, resp.text)
            like_resp = await client.post(f"{self.base_url}/{comment_id}/likes", params=self._auth_params())
            if like_resp.status_code in (200, 201):
                logger.info("Liked comment %s (fallback from %s)", comment_id, reaction_type)
                return True
            logger.warning("Failed to react to comment %s: %s %s", comment_id, resp.status_code, resp.text)
            return False


fb_client = FacebookGraphClient()
