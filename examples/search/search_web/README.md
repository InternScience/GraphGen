# Search the Web

This example searches the web for each query and saves the results as text, using [WebRouter](https://github.com/Nimbleway/webrouter).

## Quick Start

WebRouter is optional and needs Python 3.11 or newer:

```bash
pip install "webrouter>=0.17"
bash examples/search/search_web/search_web.sh
```

## Where your queries go

Queries are sent to third-party services. With `provider: auto` and no key, they go to Nimble first, then to Tavily, You.com, Exa, Parallel and Keenable if the ones before fail. The order is set by WebRouter and can change between versions.

To use only one service, name it in `search_web_config.yaml`, with its key if it needs one:

```yaml
webrouter_params:
  provider: brave
  api_key: your_key
  num_results: 5
```

## Output

Each query gives up to `num_results` results. `content` holds the title and the snippet, not the full page, and `link` holds the page URL.
