# Server tools and provider blocks

Some providers run tools themselves. Anthropic's hosted web search is one: the
model decides to search, the provider runs the search, and the results and the
citations come back inside the assistant turn. Nothing executes on your side.
`rai-sdk` calls these **server tools**.

What this SDK's codecs support:

- The **Anthropic Messages codec** (also used for Anthropic-compatible Messages
  endpoints) sends server tools and returns the provider's blocks. It reads
  hosted web search natively (`server_tool_use`, `web_search_tool_result` and
  text citations). Every other provider block it carries only as an opaque
  block, to be sent back verbatim; it does not interpret other server-tool
  features.
- The **Chat Completions codec** (OpenAI, OpenRouter's Chat Completions route,
  OpenAI-compatible endpoints) does not currently encode hosted (server) tools.
  A request that carries one fails with `Error::InvalidRequest` before it is
  sent, rather than going out without it.

## Advertising a server tool

A `ServerToolDefinition` serializes as `{"type": ..., ...fields}`, the shape the
provider documents. Server tools are sent before any function tools, and the
prompt-caching breakpoint stays on the last function tool.

```rust,no_run
use futures::StreamExt;
use rai_sdk::web_search::WebSearchOutcome;
use rai_sdk::wire::WireStreamEvent;
use rai_sdk::{ClientBuilder, Model, ServerToolDefinition};
use serde_json::json;

# async fn run() -> Result<(), Box<dyn std::error::Error>> {
let client = ClientBuilder::new()
    .from_env()
    .model(Model::claude_sonnet_46())
    .build()?;

let search = ServerToolDefinition::new("web_search_20250305")
    .with_field("name", json!("web_search"))
    .with_field("max_uses", json!(3));

let mut events = client
    .request()
    .server_tools([search])
    .prompt("What is the tallest mountain?")
    .stream_wire_events()
    .await?;

while let Some(event) = events.next().await {
    match event {
        WireStreamEvent::TextDelta { text } => print!("{text}"),
        // Read the result through the typed helper; the raw block carries
        // encrypted content that is only for sending back, never for display.
        WireStreamEvent::ServerToolResult { block, .. } => {
            if let Some(WebSearchOutcome::Results(results)) =
                WebSearchOutcome::from_result_block(&block)
            {
                for result in results {
                    println!("\n[source] {}", result.title.as_deref().unwrap_or(&result.url));
                }
            }
        }
        // Other events (provider blocks among them) are kept for replay, not
        // printed: only their kind is shown here.
        other => eprintln!("[{}]", other.tag()),
    }
}
# Ok(())
# }
```

A `"type"` key among the fields is rejected with `Error::InvalidRequest`; the
type comes from `ServerToolDefinition::new`.

## Provider blocks on the stream

With server tools advertised, or with `.provider_blocks(true)` on the request,
`stream_wire_events()` reports every finished block of the assistant turn as the
provider sent it, alongside the usual text deltas:

| `"type"` | Block |
| --- | --- |
| `text_block` | A text block with its full text and, when present, its `citations`, raw and in arrival order. |
| `tool_use_block` | A client `tool_use` block with every field the provider sent. |
| `server_tool_call` | A `server_tool_use` block, with its input assembled. |
| `server_tool_result` | A `*_tool_result` block, verbatim, encrypted fields included. |
| `opaque_block` | A block the SDK does not interpret, such as signed or redacted thinking. |

Each carries the block's `index` in the message. The `rai_sdk::web_search`
module reads result blocks and citations for display:

```rust
use rai_sdk::web_search::{WebSearchCitation, WebSearchOutcome};
use serde_json::json;

let result = json!({
    "type": "web_search_tool_result",
    "tool_use_id": "srvtoolu_1",
    "content": [{ "type": "web_search_result", "url": "https://example.com/peaks", "title": "Peaks" }]
});
if let Some(WebSearchOutcome::Results(results)) = WebSearchOutcome::from_result_block(&result) {
    assert_eq!(results[0].url, "https://example.com/peaks");
}

let citation = json!({
    "type": "web_search_result_location",
    "url": "https://example.com/peaks",
    "cited_text": "The summit is high."
});
assert!(WebSearchCitation::from_citation(&citation).is_some());
```

Without the opt-in, a stream carries exactly the events it always has and
announces `protocol_version` 1. With it, `message_start` announces
`WIRE_PROTOCOL_VERSION_PROVIDER_BLOCKS` (2), because a client built against an
older `rai-sdk` cannot parse the new event types and should refuse the stream
up front.

## Sending a turn back

The blocks are what the provider needs to see again in the next request of the
same conversation: in a tool round, and when a turn stops with
`finish_reason == "pause_turn"`, which is continued by sending the turn back as
the final message with no user message after it. Build the message from the
blocks, ordered by `index`:

```rust
use rai_sdk::{ContentBlock, Message};
use serde_json::json;

let turn = Message::assistant_with_blocks(vec![
    ContentBlock::ProviderBlock { block: json!({ "type": "text", "text": "Searching." }) },
    ContentBlock::ProviderBlock {
        block: json!({
            "type": "tool_use", "id": "toolu_1", "name": "lookup", "input": { "key": "a" }
        }),
    },
]);
// The tool calls are derived from the blocks.
assert_eq!(turn.tool_calls[0].id, "toolu_1");
```

`StreamAccumulator` builds the same message for a stream that carried
server-tool activity, citations or opaque blocks. A non-streaming
`generate_once()` response that contains them comes back in this form too, so
the same replay works; a plain response keeps its usual shape.

Provider blocks are never written to logs: `Debug` output names the block type
and nothing else.

## Incomplete streams

When server tools are advertised, provider blocks are replayed, or the request
opted in, a stream that ends with a block still open or without the provider's
end-of-message event ends in `Error::IncompleteStream` (on the wire, an `error`
event of kind `incomplete_stream`) instead of passing for a complete turn.
`StreamAccumulator::finish()` also rejects block indices that repeat or leave a
gap.

## Usage

`Usage::server_tool_use` reports `web_search_requests` and `web_fetch_requests`
when the provider counts them; a `null` count reads as `None`.
