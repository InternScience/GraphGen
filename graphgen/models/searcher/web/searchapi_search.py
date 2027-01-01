"""
To use SearchApi (https://www.searchapi.io/docs/google),
set SEARCHAPI_API_KEY in `.env`, or pass the key as `api_key`.
"""

import json
import os
import time
from typing import Optional

import requests
from fastapi import HTTPException

from graphgen.utils import logger

SEARCHAPI_ENDPOINT = "https://www.searchapi.io/api/v1/search"


def _text(row: dict, key: str) -> str:
    value = row.get(key)
    return value.strip() if isinstance(value, str) else ""


class SearchApiSearch:
    """
    SearchApi client to search the web with Google.
    """

    def __init__(self, api_key: Optional[str] = None, api_timeout: int = 30):
        """
        Initialize the SearchApi client.
        :param api_key: Your SearchApi key. Defaults to the SEARCHAPI_API_KEY environment variable.
        :param api_timeout: Timeout in seconds to connect, for each read and for the whole body.
        """
        key = str(api_key or os.environ.get("SEARCHAPI_API_KEY") or "").strip()
        if not key:
            raise ValueError(
                "SearchApiSearch needs a key: set SEARCHAPI_API_KEY or `api_key`."
            )
        if not (key.isascii() and key.isprintable()):
            raise ValueError(
                "The SearchApi key has characters that are not allowed in a key."
            )
        self.api_key = key
        self.api_timeout = api_timeout

    def search(self, query: str, num_results: int = 1):
        """
        Search with Google through SearchApi and return the contexts.
        :param query: The searcher query.
        :param num_results: The number of results to return. One search gives up to 10.
        :return: A list of searcher results with "title", "link", "snippet", "date" and "domain" keys.
            "link" can be a google.com redirect, "domain" is the site Google shows.
        """
        data = self._request(query)
        rows = data.get("organic_results")
        error = data.get("error")
        if error:
            if "return any results" in str(error):
                return []
            message = str(error).replace(self.api_key, "***")[:200]
            raise HTTPException(502, f"SearchApi error: {message}")
        if rows is None:
            metadata = data.get("search_metadata")
            if isinstance(metadata, dict) and metadata.get("status") == "Success":
                return []
        if not isinstance(rows, list):
            raise HTTPException(502, "SearchApi sent an unexpected answer.")

        # Rows can also carry inline base64 images, so only these fields are kept.
        results = [
            {
                key: _text(row, key)
                for key in ("title", "link", "snippet", "date", "domain")
            }
            for row in rows
            if isinstance(row, dict) and _text(row, "link")
        ][:num_results]
        if len(results) < num_results:
            logger.warning(
                "SearchApi gave %d of the %d results asked for",
                len(results),
                num_results,
            )
        return results

    def _request(self, query: str) -> dict:
        """
        Send one search and return the decoded answer.
        """
        deadline = time.monotonic() + self.api_timeout
        body = bytearray()
        # Errors are raised without their cause, which can hold the request.
        try:
            with requests.get(
                SEARCHAPI_ENDPOINT,
                headers={"Authorization": f"Bearer {self.api_key}"},
                params={"engine": "google", "q": query},
                timeout=self.api_timeout,
                stream=True,
            ) as response:
                status = response.status_code
                if status == 200:
                    # `timeout` only limits each read, so a slow body needs its own check.
                    for chunk in response.iter_content(1024):
                        body += chunk
                        if time.monotonic() > deadline:
                            raise requests.Timeout
        except requests.RequestException as e:
            # A body that stalls raises ConnectionError, not Timeout.
            if isinstance(e, requests.Timeout) or time.monotonic() > deadline:
                raise HTTPException(
                    504, f"SearchApi did not answer in {self.api_timeout} seconds."
                ) from None
            raise HTTPException(502, "Could not reach SearchApi.") from None

        if status == 401:
            raise HTTPException(
                401,
                "SearchApi rejected the key. Check SEARCHAPI_API_KEY or `api_key`.",
            )
        if status == 429:
            raise HTTPException(
                429, "SearchApi rate limit or search quota reached for this key."
            )
        if status != 200:
            raise HTTPException(502, f"SearchApi answered with status {status}.")

        try:
            data = json.loads(body)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise HTTPException(502, "SearchApi sent an unexpected answer.")
        return data
