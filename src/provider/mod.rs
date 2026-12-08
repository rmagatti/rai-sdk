//! Provider implementations and the low-level streaming event they emit.
//!
//! Each provider module wraps one HTTP API and translates the crate's
//! provider-agnostic [`Prompt`](crate::Prompt)/[`Response`](crate::Response)
//! types to and from that API's wire format. Modules are gated behind the
//! matching Cargo feature (`openai`, `anthropic`, `openrouter`), all of which
//! are enabled by default.
//!
//! `openai_compatible` is the exception to one module per service: it targets
//! the OpenAI Chat Completions *format* as implemented by self-hosted and
//! third-party servers, so the endpoint is named per client. It shares the
//! `openai` feature because it also shares that module's request builder and
//! stream parser.
//!
//! Most code should go through [`Client`](crate::Client) instead of using these
//! types directly; they are public so that advanced callers can drive a single
//! provider, and because streaming surfaces [`ProviderStreamEvent`].

#[cfg(feature = "openai")]
pub mod openai;

#[cfg(feature = "openai")]
pub mod openai_compatible;

#[cfg(feature = "anthropic")]
pub mod anthropic;

#[cfg(feature = "openrouter")]
pub mod openrouter;

#[cfg(feature = "openai")]
pub use openai::OpenAIProvider;

#[cfg(feature = "openai")]
pub use openai_compatible::OpenAICompatibleProvider;

#[cfg(feature = "anthropic")]
pub use anthropic::AnthropicProvider;

#[cfg(feature = "openrouter")]
pub use openrouter::OpenRouterProvider;

#[cfg(any(feature = "openai", feature = "anthropic", feature = "openrouter"))]
mod usage;

use crate::message::Usage;

/// Refuse server tools on a codec that has no way to send them.
///
/// The SDK's Chat Completions codec does not currently encode hosted (server)
/// tools, so a request that advertises one fails here instead of quietly going
/// out without it.
#[cfg(any(feature = "openai", feature = "openrouter"))]
pub(crate) fn reject_server_tools(
    provider: crate::error::ProviderKind,
    server_tools: &[crate::message::ServerToolDefinition],
) -> crate::error::Result<()> {
    match server_tools.first() {
        None => Ok(()),
        Some(tool) => Err(crate::error::Error::InvalidRequest(format!(
            "server tool '{}' cannot be sent to {provider}: the SDK's Chat Completions \
             codec does not currently encode hosted (server) tools",
            tool.tool_type
        ))),
    }
}

/// Build the HTTP client with a deterministic TLS backend.
///
/// Cargo features are additive, so a downstream dependency can enable both
/// reqwest backends even when this crate requested only one. reqwest 0.13
/// otherwise prefers native-tls in that situation. rai-sdk keeps its documented
/// rustls default by selecting rustls explicitly whenever it is available.
#[cfg(any(feature = "openai", feature = "anthropic", feature = "openrouter"))]
pub(crate) fn http_client_builder() -> reqwest::ClientBuilder {
    let builder = reqwest::Client::builder();

    #[cfg(feature = "rustls-tls")]
    let builder = builder.tls_backend_rustls();

    #[cfg(all(not(feature = "rustls-tls"), feature = "native-tls"))]
    let builder = builder.tls_backend_native();

    builder
}

/// The most bytes an incomplete server-sent event may hold before the stream
/// is failed rather than buffered further.
#[cfg(any(feature = "openai", feature = "anthropic", feature = "openrouter"))]
const MAX_PENDING_SSE_BYTES: usize = 16 * 1024 * 1024;

/// Raw response bytes not yet split into complete server-sent events.
///
/// Network chunks can end in the middle of a multi-byte UTF-8 character, so
/// bytes are buffered as they arrive and decoded only once a whole event
/// (terminated by a blank line) is present.
#[cfg(any(feature = "openai", feature = "anthropic", feature = "openrouter"))]
#[derive(Debug, Default)]
pub(crate) struct SseBuffer {
    pending: Vec<u8>,
}

#[cfg(any(feature = "openai", feature = "anthropic", feature = "openrouter"))]
impl SseBuffer {
    /// Append a network chunk.
    ///
    /// # Errors
    ///
    /// [`Error::Stream`](crate::Error::Stream) when an event grows past
    /// [`MAX_PENDING_SSE_BYTES`] without being terminated.
    pub(crate) fn push(&mut self, chunk: &[u8]) -> crate::error::Result<()> {
        self.pending.extend_from_slice(chunk);
        if self.pending.len() > MAX_PENDING_SSE_BYTES {
            return Err(crate::error::Error::Stream(format!(
                "server-sent event exceeded {MAX_PENDING_SSE_BYTES} bytes without terminating"
            )));
        }
        Ok(())
    }

    /// Take the next complete event, decoded as UTF-8, without its blank-line
    /// terminator.
    pub(crate) fn next_event(&mut self) -> Option<String> {
        let end = self.pending.windows(2).position(|pair| pair == b"\n\n")?;
        let event = String::from_utf8_lossy(&self.pending[..end]).into_owned();
        self.pending.drain(..end + 2);
        Some(event)
    }
}

/// A low-level event decoded from a provider's server-sent event stream.
///
/// This is the raw shape yielded by
/// [`RequestBuilder::stream`](crate::RequestBuilder::stream). Providers differ
/// in how they chunk tool calls, so tool arguments arrive as a
/// [`ProviderStreamEvent::ToolCallStart`] followed by any number of
/// [`ProviderStreamEvent::ToolCallChunk`]s that must be concatenated. For a
/// pre-assembled view, use
/// [`RequestBuilder::generate_stream_events`](crate::RequestBuilder::generate_stream_events).
///
/// The `Debug` output of the server-tool and citation variants names the block
/// types only, so provider block contents never reach logs.
#[derive(Clone)]
pub enum ProviderStreamEvent {
    /// A fragment of assistant text to append to the output so far.
    Text(String),
    /// A tool call has begun; its arguments follow in later chunks.
    ToolCallStart {
        /// Provider-assigned call identifier.
        id: String,
        /// Name of the tool the model wants to run.
        name: String,
    },
    /// A fragment of the JSON argument string for a tool call.
    ToolCallChunk {
        /// Identifier of the call these arguments belong to.
        id: String,
        /// Partial JSON text to append to previously received fragments.
        arguments: String,
    },
    /// A provider-executed server tool call, complete with its input.
    ///
    /// Emitted when the provider's `server_tool_use` block closes. The provider
    /// runs the tool itself, so there is nothing to execute; `block` is the
    /// block to send back in a later request of the same conversation.
    ServerToolCall {
        /// The block's position in the assistant message.
        index: u32,
        /// Provider-assigned call identifier.
        id: String,
        /// Name of the server tool, e.g. `web_search`.
        name: String,
        /// The assembled input: `{}` when none was streamed, or the raw text as
        /// a JSON string when the fragments did not parse.
        input: serde_json::Value,
        /// The replayable block: the start event's block with `input` filled in.
        block: serde_json::Value,
    },
    /// The result of a provider-executed server tool, as the provider sent it.
    ServerToolResult {
        /// The block's position in the assistant message.
        index: u32,
        /// Identifier of the server tool call this result answers.
        tool_use_id: String,
        /// The whole result block, verbatim, including any encrypted fields.
        block: serde_json::Value,
    },
    /// A text block has closed; this is the block as the provider sent it.
    ///
    /// Emitted at every text block's end, cited or not, after its last
    /// [`ProviderStreamEvent::Text`] fragment. `block` is
    /// `{"type":"text","text": <the whole text>, "citations": [...]}` plus any
    /// other field the block started with; `citations` holds the raw citation
    /// objects in arrival order and is present only when there are any.
    TextBlock {
        /// The block's position in the assistant message.
        index: u32,
        /// The replayable text block.
        block: serde_json::Value,
    },
    /// A client `tool_use` block has closed; this is the block as the provider
    /// sent it, with its streamed input assembled.
    ///
    /// Emitted after the call's [`ProviderStreamEvent::ToolCallChunk`]s. The
    /// block keeps every field the provider sent (for example `caller`), so it
    /// replays unchanged.
    ToolUseBlock {
        /// The block's position in the assistant message.
        index: u32,
        /// Provider-assigned call identifier.
        id: String,
        /// The replayable `tool_use` block.
        block: serde_json::Value,
    },
    /// A provider block the SDK does not interpret has closed: signed
    /// `thinking` or `redacted_thinking`.
    ///
    /// Its content is never surfaced as text; `block` exists only to be sent
    /// back unchanged, in place, in a later request of the same turn.
    OpaqueBlock {
        /// The block's position in the assistant message.
        index: u32,
        /// The replayable block, verbatim (signature or `data` included).
        block: serde_json::Value,
    },
    /// A cumulative usage snapshot or generation stop.
    ///
    /// Depending on the provider, the finish reason and usage may arrive in
    /// separate `Done` events. A usage-only event need not end the stream;
    /// merge its reported fields rather than summing snapshots.
    Done {
        /// Why generation stopped, e.g. `"stop"` or `"tool_use"`.
        finish_reason: Option<String>,
        /// Token usage, when the provider reports it.
        usage: Option<Usage>,
    },
}

impl ProviderStreamEvent {
    /// Whether this is one of the replayable provider-block events
    /// (server-tool activity, finished text, tool-use or opaque blocks).
    ///
    /// These are emitted only when the caller opts in with
    /// [`RequestBuilder::provider_blocks`](crate::RequestBuilder::provider_blocks)
    /// or advertises server tools; otherwise a stream carries exactly the
    /// events it always has.
    pub fn is_provider_block_event(&self) -> bool {
        matches!(
            self,
            Self::ServerToolCall { .. }
                | Self::ServerToolResult { .. }
                | Self::TextBlock { .. }
                | Self::ToolUseBlock { .. }
                | Self::OpaqueBlock { .. }
        )
    }
}

impl std::fmt::Debug for ProviderStreamEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use crate::message::RedactedBlock;

        match self {
            Self::Text(text) => f.debug_tuple("Text").field(text).finish(),
            Self::ToolCallStart { id, name } => f
                .debug_struct("ToolCallStart")
                .field("id", id)
                .field("name", name)
                .finish(),
            Self::ToolCallChunk { id, arguments } => f
                .debug_struct("ToolCallChunk")
                .field("id", id)
                .field("arguments", arguments)
                .finish(),
            Self::ServerToolCall {
                index,
                id,
                name,
                block,
                ..
            } => f
                .debug_struct("ServerToolCall")
                .field("index", index)
                .field("id", id)
                .field("name", name)
                .field("input", &"<redacted>")
                .field("block", &RedactedBlock(block))
                .finish(),
            Self::ServerToolResult {
                index,
                tool_use_id,
                block,
            } => f
                .debug_struct("ServerToolResult")
                .field("index", index)
                .field("tool_use_id", tool_use_id)
                .field("block", &RedactedBlock(block))
                .finish(),
            Self::TextBlock { index, block } => f
                .debug_struct("TextBlock")
                .field("index", index)
                .field("block", &RedactedBlock(block))
                .finish(),
            Self::ToolUseBlock { index, id, block } => f
                .debug_struct("ToolUseBlock")
                .field("index", index)
                .field("id", id)
                .field("block", &RedactedBlock(block))
                .finish(),
            Self::OpaqueBlock { index, block } => f
                .debug_struct("OpaqueBlock")
                .field("index", index)
                .field("block", &RedactedBlock(block))
                .finish(),
            Self::Done {
                finish_reason,
                usage,
            } => f
                .debug_struct("Done")
                .field("finish_reason", finish_reason)
                .field("usage", usage)
                .finish(),
        }
    }
}
