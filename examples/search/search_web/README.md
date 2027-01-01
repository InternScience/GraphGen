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

## Use SearchApi instead

[SearchApi](https://www.searchapi.io/docs/google) returns Google results, needs a key and no extra package. Set `SEARCHAPI_API_KEY` in your `.env` file, then replace `data_source` and `webrouter_params` in `search_web_config.yaml`:

```yaml
data_source: searchapi
searchapi_params:
  num_results: 5 # up to 10
```

The key can also go in `searchapi_params` as `api_key`, which wins over the variable. Each run saves a copy of its config in the output folder, and that copy would include the key.

Each query is one search on your SearchApi account. Some links are `google.com` redirects, so every result also has a `domain` field with the site Google shows, and a `date` when there is one.

## Output

Each query gives up to `num_results` results. `content` holds the title and the snippet, not the full page, and `link` holds the page URL.
