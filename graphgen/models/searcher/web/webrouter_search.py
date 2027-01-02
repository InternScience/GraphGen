"""
To use WebRouter (https://github.com/Nimbleway/webrouter),
install it with `pip install "webrouter>=0.17"` (Python 3.11 or newer).
It searches the web with no API key; pass a backend name and its key to use a keyed backend.
With no key, queries go to third-party services: Nimble first, then Tavily, You.com, Exa,
Parallel and Keenable if the ones before fail. Name a provider to use only that one.
"""

from fastapi import HTTPException

from graphgen.utils import logger


class WebRouterSearch:
    """
    WebRouter Search client to search the web with or without an API key.
    """

    def __init__(self, provider: str = "auto", api_key: str = None):
        """
        Initialize the WebRouter Search client.
        :param provider: The WebRouter search backend. Defaults to "auto",
            which uses the keyless backends and falls back between them.
        :param api_key: An API key for the backend named in `provider`.
            Keys in environment variables are never read.
        """
        if api_key and provider == "auto":
            raise ValueError("Pass a backend name as `provider` along with `api_key`.")
        self.provider = provider
        self.provider_config = {provider: {"api_key": api_key}} if api_key else {}

    def search(self, query: str, num_results: int = 1):
        """
        Search with WebRouter and return the contexts.
        :param query: The searcher query.
        :param num_results: The number of results to return.
        :return: A list of searcher results with "title", "link" and "snippet" keys.
        """
        try:
            # pylint: disable=import-outside-toplevel
            from web_router import WebRouter
        except ImportError as e:
            raise ImportError(
                'WebRouterSearch needs webrouter (Python 3.11+): pip install "webrouter>=0.17"'
            ) from e

        try:
            with WebRouter(
                self.provider,
                provider_config=self.provider_config,
                use_environment=False,
            ) as router:
                response = router.search(
                    query, max_results=num_results, data_apis=False
                )
        except Exception as e:  # pylint: disable=broad-exception-caught
            logger.error("Search engine error: %s", e)
            raise HTTPException(502, "Search engine error.") from e

        return [
            {
                "title": result.title or "",
                "link": result.url or "",
                "snippet": result.description or result.content or "",
            }
            for result in (response.results or [])[:num_results]
        ]
