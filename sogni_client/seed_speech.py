"""Private Seed voices and pronunciation settings for the authenticated artist."""

from __future__ import annotations

import base64
from typing import Any
from urllib.parse import quote


class SeedSpeech:
    def __init__(self, rest: Any) -> None:
        self._rest = rest

    @staticmethod
    def _voice(voice_id: str) -> str:
        return "/v1/seed-speech/voices/" + quote(voice_id, safe="")

    async def voices(self, after: str | None = None) -> dict[str, Any]:
        reply = await self._rest.get("/v1/seed-speech/voices", {"after": after} if after else {})
        return reply["data"]

    async def voice(self, voice_id: str) -> dict[str, Any]:
        return (await self._rest.get(self._voice(voice_id)))["data"]

    async def enroll(
        self,
        voice_id: str,
        *,
        name: str,
        audio: bytes,
        format: str,
        language: int,
        rights_confirmed: bool,
        transcript: str | None = None,
    ) -> dict[str, Any]:
        """Use a fresh UUID per recording, reusing it on an enrollment retry."""
        body = {
            "name": name,
            "audio": base64.b64encode(audio).decode("ascii"),
            "format": format,
            "language": language,
            "rightsConfirmed": rights_confirmed,
            **({"transcript": transcript} if transcript is not None else {}),
        }
        return (await self._rest.post(self._voice(voice_id), body))["data"]

    async def rename(self, voice_id: str, name: str) -> dict[str, Any]:
        return (await self._rest.post(self._voice(voice_id) + "/name", {"name": name}))["data"]

    async def remove(self, voice_id: str) -> None:
        await self._rest.delete(self._voice(voice_id))

    async def dictionary(self) -> dict[str, Any]:
        return (await self._rest.get("/v1/seed-speech/dictionary"))["data"]

    async def save_dictionary(self, tone: list[str], revision: int) -> dict[str, Any]:
        return (
            await self._rest.post(
                "/v1/seed-speech/dictionary", {"tone": tone, "revision": revision}
            )
        )["data"]
