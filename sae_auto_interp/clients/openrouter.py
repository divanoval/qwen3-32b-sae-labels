import json
from asyncio import sleep

import httpx

from ..logger import logger
from .client import Client


class Response:
    def __init__(self, response):
        self.text = response


class OpenRouter(Client):
    def __init__(
        self,
        model: str,
        api_key: str = None,
        base_url: str = "https://openrouter.ai/api/v1/chat/completions",
        timeout: float = 120.0,
    ):
        super().__init__(model)
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.url = base_url
        self.client = httpx.AsyncClient(timeout=timeout)

    def postprocess(self, response):
        response_json = response.json()
        msg = response_json["choices"][0]["message"]["content"]
        return Response(msg)

    async def generate(self, prompt, raw=False, max_retries=4, **kwargs):
        kwargs.pop("schema", None)
        max_tokens = kwargs.pop("max_tokens", 500)
        temperature = kwargs.pop("temperature", 1.0)
        data = {
            "model": self.model,
            "messages": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        last_exc = None
        for attempt in range(max_retries):
            try:
                response = await self.client.post(url=self.url, json=data, headers=self.headers)
                if response.status_code != 200:
                    logger.warning(
                        f"attempt {attempt+1}: HTTP {response.status_code}: {response.text[:300]}"
                    )
                    last_exc = RuntimeError(f"HTTP {response.status_code}")
                    await sleep(2 ** attempt)
                    continue
                if raw:
                    return response.json()
                return self.postprocess(response)
            except Exception as e:
                last_exc = e
                logger.warning(f"attempt {attempt+1}: {type(e).__name__}: {str(e)[:200]}")
                await sleep(2 ** attempt)
        logger.error(f"All {max_retries} attempts failed. last: {last_exc}")
        raise RuntimeError(f"Failed after {max_retries} attempts: {last_exc}")
