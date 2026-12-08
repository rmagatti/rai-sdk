//! OpenAI Chat Completions provider.
//!
//! Talks to `POST {base_url}/chat/completions` (default base URL
//! `https://api.openai.com/v1`), supporting non-streaming and streaming
//! generation, tool calling, JSON mode, and strict JSON-Schema structured
//! output. Text and image content blocks are translated; audio, video, and file
//! blocks are not yet supported.
//!
//! Reasoning (o-series) models do not accept `temperature`/`top_p`, so those
//! fields are dropped automatically for them.
//!
//! [`GenerationConfig::with_reasoning_effort`](crate::GenerationConfig::with_reasoning_effort)
//! goes out as `reasoning_effort`, the level's name unchanged. OpenAI documents
//! the field for reasoning models, with the values `none`, `minimal`, `low`,
//! `medium`, `high`, `xhigh` and `max`, and not every model supports every
//! value: OpenAI rejects a level the model does not support.
//!
//! # Shared with the OpenAI-compatible provider
//!
//! The Chat Completions request shape and SSE framing are not OpenAI-specific,
//! so this module's internal request builder and stream parser are also used by
//! [`openai_compatible`](super::openai_compatible). Both are parameterized
//! where the two endpoints legitimately differ, rather than branching on which
//! provider called them.

use super::usage::ChatCompletionsUsage;

use std::pin::Pin;

use bytes::Bytes;
use futures::Stream;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use tokio_stream::StreamExt;
use tracing::{debug, error, info, instrument};

use crate::{
    config::Config,
    error::{Error, ProviderKind, Result},
    message::{
        ContentBlock, ImageSource, Message, Prompt, Response, ToolCall, ToolDefinition, Usage,
    },
    model::OpenAIModel,
};

const OPENAI_API_URL: &str = "https://api.openai.com/v1";

/// OpenAI provider implementation.
///
/// Stores the API key, base URL, and HTTP client at construction time.
pub struct OpenAIProvider {
    client: Client,
    api_key: String,
    base_url: String,
}

impl std::fmt::Debug for OpenAIProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAIProvider")
            .field("base_url", &self.base_url)
            .field("api_key", &"[REDACTED]")
            .finish()
    }
}

impl OpenAIProvider {
    /// Create a new OpenAI provider from configuration.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ProviderNotConfigured`] if no OpenAI API key is
    /// available, or [`Error::Config`] if the HTTP client cannot be built.
    pub fn new(config: &Config) -> Result<Self> {
        let api_key = config
            .openai_key()
            .ok_or(Error::ProviderNotConfigured(ProviderKind::OpenAI))?;

        let base_url = config
            .openai_base_url
            .clone()
            .unwrap_or_else(|| OPENAI_API_URL.to_string());

        let client = super::http_client_builder()
            .timeout(std::time::Duration::from_secs(config.timeout()))
            .build()
            .map_err(|e| Error::Config(format!("Failed to create HTTP client: {e}")))?;

        Ok(Self {
            client,
            api_key,
            base_url,
        })
    }

    /// Generate a completion (non-streaming) without server tools.
    ///
    /// Equivalent to [`generate_with_server_tools`](Self::generate_with_server_tools)
    /// with no server tools.
    ///
    /// # Errors
    ///
    /// Same as [`generate_with_server_tools`](Self::generate_with_server_tools).
    pub async fn generate(
        &self,
        model: &OpenAIModel,
        prompt: &Prompt,
        config: &crate::generation::GenerationConfig,
        tool_definitions: Option<&[ToolDefinition]>,
    ) -> Result<Response> {
        self.generate_with_server_tools(model, prompt, config, tool_definitions, &[])
            .await
    }

    /// Generate a completion (non-streaming).
    ///
    /// Server tools are refused with [`Error::InvalidRequest`]: the SDK's Chat
    /// Completions codec does not currently encode hosted (server) tools.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidRequest`] if `server_tools` is non-empty, since
    /// the SDK's Chat Completions codec does not currently encode hosted
    /// (server) tools.
    ///
    /// Returns [`Error::Http`] if the request cannot be sent,
    /// [`Error::Auth`]/[`Error::RateLimit`]/[`Error::InvalidRequest`]/[`Error::Request`]
    /// depending on the status code OpenAI replies with, and [`Error::Request`]
    /// if the response contains no choices or a tool call with unparseable
    /// arguments.
    #[instrument(skip(self, prompt, config))]
    pub async fn generate_with_server_tools(
        &self,
        model: &OpenAIModel,
        prompt: &Prompt,
        config: &crate::generation::GenerationConfig,
        tool_definitions: Option<&[ToolDefinition]>,
        server_tools: &[crate::message::ServerToolDefinition],
    ) -> Result<Response> {
        info!(model = model.as_str(), "Generating completion with OpenAI");

        super::reject_server_tools(ProviderKind::OpenAI, server_tools)?;
        let request = self.build_request(model, prompt, config, false, tool_definitions);
        let url = format!("{}/chat/completions", self.base_url);

        debug!(url = %url, "Sending request to OpenAI");
        debug!(request_payload = ?request, "OpenAI request payload");

        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&request)
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let error_body = response.text().await.unwrap_or_default();
            error!(status = %status, body = %error_body, "OpenAI request failed");
            return Err(self.parse_error(status.as_u16(), &error_body));
        }

        let response_body: OpenAIResponse = response.json().await?;
        debug!(response_payload = ?response_body, "OpenAI response payload");
        self.parse_response(model, response_body)
    }

    /// Generate a completion (streaming) without server tools.
    ///
    /// Equivalent to [`generate_stream_with_server_tools`](Self::generate_stream_with_server_tools)
    /// with no server tools.
    ///
    /// # Errors
    ///
    /// Same as [`generate_stream_with_server_tools`](Self::generate_stream_with_server_tools).
    pub async fn generate_stream(
        &self,
        model: &OpenAIModel,
        prompt: &Prompt,
        config: &crate::generation::GenerationConfig,
        tool_definitions: Option<&[ToolDefinition]>,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<crate::provider::ProviderStreamEvent>> + Send>>>
    {
        self.generate_stream_with_server_tools(model, prompt, config, tool_definitions, &[])
            .await
    }

    /// Generate a completion with streaming.
    ///
    /// Server tools are refused with [`Error::InvalidRequest`]: the SDK's Chat
    /// Completions codec does not currently encode hosted (server) tools.
    ///
    /// The returned stream yields
    /// [`ProviderStreamEvent`](crate::provider::ProviderStreamEvent) values and
    /// ends when OpenAI sends its `[DONE]` sentinel. Unparseable SSE payloads
    /// are logged and skipped rather than terminating the stream.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`OpenAIProvider::generate`] while opening
    /// the stream. Transport failures encountered mid-stream are yielded as
    /// [`Error::Stream`] items.
    #[instrument(skip(self, prompt, config))]
    pub async fn generate_stream_with_server_tools(
        &self,
        model: &OpenAIModel,
        prompt: &Prompt,
        config: &crate::generation::GenerationConfig,
        tool_definitions: Option<&[ToolDefinition]>,
        server_tools: &[crate::message::ServerToolDefinition],
    ) -> Result<Pin<Box<dyn Stream<Item = Result<crate::provider::ProviderStreamEvent>> + Send>>>
    {
        super::reject_server_tools(ProviderKind::OpenAI, server_tools)?;
        let request = self.build_request(model, prompt, config, true, tool_definitions);
        let url = format!("{}/chat/completions", self.base_url);

        debug!(url = %url, "Sending streaming request to OpenAI");

        let response = self
            .client
            .post(&url)
            .header("Authorization", format!("Bearer {}", self.api_key))
            .header("Content-Type", "application/json")
            .json(&request)
            .send()
            .await?;

        let status = response.status();
        if !status.is_success() {
            let error_body = response.text().await.unwrap_or_default();
            error!(status = %status, body = %error_body, "OpenAI streaming request failed");
            return Err(self.parse_error(status.as_u16(), &error_body));
        }

        let byte_stream = response.bytes_stream();

        Ok(Box::pin(parse_chat_completions_sse(byte_stream)))
    }

    fn build_request(
        &self,
        model: &OpenAIModel,
        prompt: &Prompt,
        config: &crate::generation::GenerationConfig,
        stream: bool,
        tool_definitions: Option<&[ToolDefinition]>,
    ) -> OpenAIRequest {
        build_chat_request(
            prompt,
            config,
            ChatRequestOptions {
                model: model.as_str(),
                stream,
                tool_definitions,
                // Reasoning models (o1, o3) don't support temperature.
                drop_sampling_params: model.is_reasoning_model(),
                strict_json_schema: true,
            },
        )
    }

    fn parse_response(&self, model: &OpenAIModel, response: OpenAIResponse) -> Result<Response> {
        let choice = response.choices.first().ok_or_else(|| Error::Request {
            provider: ProviderKind::OpenAI,
            message: "No choices in response".to_string(),
        })?;

        let content = choice.message.content.clone().unwrap_or_default();
        let tool_calls = choice
            .message
            .tool_calls
            .clone()
            .unwrap_or_default()
            .into_iter()
            .map(|tc| {
                let arguments = serde_json::from_str(&tc.function.arguments).map_err(|error| {
                    Error::Request {
                        provider: ProviderKind::OpenAI,
                        message: format!(
                            "Invalid tool arguments returned for '{}': {error}",
                            tc.function.name
                        ),
                    }
                })?;

                Ok(ToolCall {
                    id: tc.id,
                    name: tc.function.name,
                    arguments,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let usage = response.usage.map(Usage::from);

        info!(
            model = model.as_str(),
            finish_reason = ?choice.finish_reason,
            "Received response from OpenAI"
        );

        Ok(Response {
            messages: vec![Message::assistant_with_tool_calls(content, tool_calls)],
            usage,
            model: model.as_str().to_string(),
            provider: ProviderKind::OpenAI,
            finish_reason: choice.finish_reason.clone(),
        })
    }

    fn parse_error(&self, status: u16, body: &str) -> Error {
        if let Some(message) = parse_error_message(body) {
            return match status {
                401 => Error::Auth {
                    provider: ProviderKind::OpenAI,
                    message,
                },
                429 => Error::RateLimit {
                    provider: ProviderKind::OpenAI,
                    message,
                },
                400 => Error::InvalidRequest(message),
                _ => Error::Request {
                    provider: ProviderKind::OpenAI,
                    message,
                },
            };
        }

        Error::Request {
            provider: ProviderKind::OpenAI,
            message: format!("HTTP {status}: {body}"),
        }
    }
}

// ── Shared Chat Completions plumbing ───────────────────────────────────────

/// Pull the human-readable message out of a Chat Completions error body.
///
/// Returns `None` when the body is not the documented `{"error":{"message":…}}`
/// envelope, which is the caller's cue to fall back to reporting the raw status
/// and text.
pub(crate) fn parse_error_message(body: &str) -> Option<String> {
    serde_json::from_str::<OpenAIErrorResponse>(body)
        .ok()
        .map(|response| response.error.message)
}

/// The parts of a Chat Completions request that differ between the endpoints
/// this crate talks to.
///
/// Everything else — message translation, sampling parameters, tool
/// definitions, `response_format` selection — is identical, so it lives in
/// [`build_chat_request`] once.
pub(crate) struct ChatRequestOptions<'a> {
    /// Model identifier to send in the body.
    pub model: &'a str,
    /// Whether to ask for an SSE stream.
    pub stream: bool,
    /// Tools to advertise, if any.
    pub tool_definitions: Option<&'a [ToolDefinition]>,
    /// Whether to omit `temperature`/`top_p`, which o-series models reject.
    pub drop_sampling_params: bool,
    /// Value for `response_format.json_schema.strict`.
    ///
    /// OpenAI's strict mode is a hard guarantee worth asking for. Third-party
    /// endpoints implement it unevenly — some reject the flag, some accept and
    /// ignore it — and this crate validates structured output against the
    /// schema client-side regardless, so they get `false`.
    pub strict_json_schema: bool,
}

/// Translate a prompt and generation config into a Chat Completions body.
pub(crate) fn build_chat_request(
    prompt: &Prompt,
    config: &crate::generation::GenerationConfig,
    options: ChatRequestOptions<'_>,
) -> OpenAIRequest {
    let messages: Vec<OpenAIMessage> = prompt
        .messages
        .iter()
        .map(|m| {
            let content = if m.is_multimodal() {
                let blocks: Vec<_> = m
                    .content_blocks
                    .iter()
                    .filter_map(|block| match block {
                        ContentBlock::Text { text } => {
                            Some(OpenAIContentBlock::Text { text: text.clone() })
                        }
                        ContentBlock::Image { source } => {
                            let url = match source {
                                ImageSource::Url { url } => url.clone(),
                                ImageSource::Base64 { media_type, data } => {
                                    format!("data:{media_type};base64,{data}")
                                }
                            };
                            Some(OpenAIContentBlock::ImageUrl {
                                image_url: OpenAIImageUrl { url },
                            })
                        }
                                                // A provider's raw text block still carries the answer text;
                        // any other native block has no Chat Completions form.
                        ContentBlock::ProviderBlock { .. } => match block.as_text() {
                            Some(text) => Some(OpenAIContentBlock::Text {
                                text: text.to_string(),
                            }),
                            None => {
                                debug!("Skipping a provider-native content block for Chat Completions");
                                None
                            }
                        },
                        // Sent as the message's `tool_calls` instead.
                        ContentBlock::ToolUse { .. } => None,
                        ContentBlock::Audio { .. }
                        | ContentBlock::Video { .. }
                        | ContentBlock::File { .. } => unimplemented!(
                            "Audio, Video, and File blocks are not yet supported for Chat Completions"
                        ),
                    })
                    .collect();
                (!blocks.is_empty()).then_some(OpenAIMessageContent::Blocks(blocks))
            } else if !m.content.is_empty() {
                Some(OpenAIMessageContent::Text(m.content.clone()))
            } else {
                None
            };

            OpenAIMessage {
                role: m.role.as_str().to_string(),
                content,
                tool_call_id: m.tool_call_id.clone(),
                tool_calls: if m.tool_calls.is_empty() {
                    None
                } else {
                    Some(
                        m.tool_calls
                            .iter()
                            .map(|tc| OpenAIRequestToolCall {
                                id: tc.id.clone(),
                                r#type: "function".to_string(),
                                function: OpenAIRequestFunctionCall {
                                    name: tc.name.clone(),
                                    arguments: tc.arguments.to_string(),
                                },
                            })
                            .collect(),
                    )
                },
            }
        })
        .collect();

    let mut request = OpenAIRequest {
        model: options.model.to_string(),
        messages,
        stream: Some(options.stream),
        stream_options: options.stream.then_some(OpenAIStreamOptions {
            include_usage: true,
        }),
        temperature: config.temperature,
        max_tokens: config.max_tokens,
        top_p: config.top_p,
        stop: config.stop_sequences.clone(),
        response_format: None,
        reasoning_effort: config.reasoning_effort,
        tools: options.tool_definitions.map(|tools| {
            tools
                .iter()
                .map(|tool| OpenAIToolDefinition {
                    r#type: "function".to_string(),
                    function: OpenAIFunctionDefinition {
                        name: tool.name.clone(),
                        description: tool.description.clone(),
                        parameters: tool.input_schema.clone(),
                    },
                })
                .collect()
        }),
    };

    if let Some(json_schema) = config.json_schema.clone() {
        request.response_format = Some(OpenAIResponseFormat::JsonSchema {
            json_schema: OpenAIJsonSchema {
                name: "structured_output".to_string(),
                schema: json_schema,
                strict: options.strict_json_schema,
            },
        });
    } else if config.json_mode == Some(true) {
        request.response_format = Some(OpenAIResponseFormat::JsonObject);
    }

    if options.drop_sampling_params {
        request.temperature = None;
        request.top_p = None;
    }

    request
}

/// Decode a Chat Completions SSE body into [`ProviderStreamEvent`]s.
///
/// [`ProviderStreamEvent`]: crate::provider::ProviderStreamEvent
///
/// Shared with [`openai_compatible`](super::openai_compatible), whose endpoints
/// diverge from OpenAI in ways this parser already tolerates:
///
/// - **`data:` with no space.** The SSE specification makes the space after the
///   field name optional, and self-hosted servers differ; exactly one leading
///   space is stripped when present.
/// - **No `[DONE]` sentinel.** Some servers just close the body. The stream
///   ends either way, on the sentinel or on end of input.
/// - **No usage.** `stream_options.include_usage` is advisory, and servers that
///   ignore it emit a `Done` carrying only the finish reason.
/// - **Tool-call deltas without an `id`.** Continuation chunks are attributed
///   to the call already in flight.
///
/// Payloads that fail to parse are logged and skipped rather than ending the
/// stream, so one unrecognized frame cannot truncate a response.
pub(crate) fn parse_chat_completions_sse<S>(
    byte_stream: S,
) -> impl Stream<Item = Result<crate::provider::ProviderStreamEvent>>
where
    S: Stream<Item = std::result::Result<Bytes, reqwest::Error>> + Send + 'static,
{
    let mut buffer = super::SseBuffer::default();

    async_stream::stream! {
    tokio::pin!(byte_stream);
    let mut current_tool_id: Option<String> = None;
    let mut usage: Option<Usage> = None;
    let mut last_finish_reason: Option<String> = None;

    'read: while let Some(chunk_result) = byte_stream.next().await {
        match chunk_result {
            Ok(bytes) => {
                if let Err(error) = buffer.push(&bytes) {
                    yield Err(error);
                    return;
                }

                while let Some(event) = buffer.next_event() {

                    for line in event.lines() {
                        if let Some(field) = line.strip_prefix("data:") {
                            let data = field.strip_prefix(' ').unwrap_or(field);
                            if data == "[DONE]" {
                                break 'read;
                            }

                            match serde_json::from_str::<OpenAIStreamResponse>(data) {
                                Ok(stream_response) => {
                                    if let Some(choice) = stream_response.choices.first() {
                                        if let Some(content) = &choice.delta.content {
                                            if !content.is_empty() {
                                                yield Ok(crate::provider::ProviderStreamEvent::Text(content.clone()));
                                            }
                                        }

                                        if let Some(tool_calls) = &choice.delta.tool_calls {
                                            for tc in tool_calls {
                                                if let Some(id) = &tc.id {
                                                    current_tool_id = Some(id.clone());
                                                    let name = tc.function.as_ref().and_then(|f| f.name.clone()).unwrap_or_default();
                                                    yield Ok(crate::provider::ProviderStreamEvent::ToolCallStart {
                                                        id: id.clone(),
                                                        name,
                                                    });
                                                }
                                                if let Some(func) = &tc.function {
                                                    if let Some(args) = &func.arguments {
                                                        let id_to_use = current_tool_id.clone().unwrap_or_default();
                                                        yield Ok(crate::provider::ProviderStreamEvent::ToolCallChunk {
                                                            id: id_to_use,
                                                            arguments: args.clone(),
                                                        });
                                                    }
                                                }
                                            }
                                        }

                                        if let Some(finish_reason) = &choice.finish_reason {
                                            last_finish_reason = Some(finish_reason.clone());
                                            if stream_response.usage.is_none() {
                                                yield Ok(crate::provider::ProviderStreamEvent::Done {
                                                    finish_reason: last_finish_reason.clone(),
                                                    usage: None,
                                                });
                                            }
                                        }
                                    }
                                    if let Some(reported) = stream_response.usage {
                                        usage.get_or_insert_with(Usage::default).merge(reported.into());
                                        yield Ok(crate::provider::ProviderStreamEvent::Done {
                                            finish_reason: last_finish_reason.clone(),
                                            usage: usage.clone(),
                                        });
                                    }
                                }
                                Err(e) => {
                                    debug!(error = %e, data = %data, "Failed to parse SSE chunk");
                                }
                            }
                        }
                    }
                }
            }
            Err(e) => {
                yield Err(Error::Stream(e.to_string()));
                return;
            }
        }
    }
    if last_finish_reason.is_none() && usage.is_some() {
        yield Ok(crate::provider::ProviderStreamEvent::Done {
            finish_reason: Some("stop".to_string()),
            usage,
        });
    }
    }
}

// ── Chat Completions wire types ────────────────────────────────────────────
//
// Shared with the OpenAI-compatible provider, which sends and receives the same
// shapes.

#[derive(Debug, Serialize)]
pub(crate) struct OpenAIRequest {
    model: String,
    messages: Vec<OpenAIMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream_options: Option<OpenAIStreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<OpenAIResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_effort: Option<crate::generation::ReasoningEffort>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<OpenAIToolDefinition>>,
}

#[derive(Debug, Serialize)]
struct OpenAIStreamOptions {
    include_usage: bool,
}

#[derive(Debug, Serialize)]
struct OpenAIToolDefinition {
    r#type: String,
    function: OpenAIFunctionDefinition,
}

#[derive(Debug, Serialize)]
struct OpenAIFunctionDefinition {
    name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    parameters: serde_json::Value,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum OpenAIResponseFormat {
    JsonObject,
    JsonSchema { json_schema: OpenAIJsonSchema },
}

#[derive(Debug, Serialize)]
struct OpenAIJsonSchema {
    name: String,
    schema: serde_json::Value,
    strict: bool,
}

#[derive(Debug, Serialize)]
struct OpenAIMessage {
    role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<OpenAIMessageContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<OpenAIRequestToolCall>>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum OpenAIMessageContent {
    Text(String),
    Blocks(Vec<OpenAIContentBlock>),
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum OpenAIContentBlock {
    Text { text: String },
    ImageUrl { image_url: OpenAIImageUrl },
}

#[derive(Debug, Serialize)]
struct OpenAIImageUrl {
    url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct OpenAIRequestToolCall {
    id: String,
    r#type: String,
    function: OpenAIRequestFunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct OpenAIRequestFunctionCall {
    name: String,
    arguments: String,
}

// ── Response types ─────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct OpenAIResponse {
    choices: Vec<OpenAIChoice>,
    usage: Option<ChatCompletionsUsage>,
}

#[derive(Debug, Deserialize)]
struct OpenAIChoice {
    message: OpenAIMessageResponse,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAIMessageResponse {
    content: Option<String>,
    tool_calls: Option<Vec<OpenAIResponseToolCall>>,
}

#[derive(Debug, Clone, Deserialize)]
struct OpenAIResponseToolCall {
    id: String,
    function: OpenAIResponseFunctionCall,
}

#[derive(Debug, Clone, Deserialize)]
struct OpenAIResponseFunctionCall {
    name: String,
    arguments: String,
}

#[derive(Debug, Deserialize)]
struct OpenAIStreamResponse {
    choices: Vec<OpenAIStreamChoice>,
    usage: Option<ChatCompletionsUsage>,
}

#[derive(Debug, Deserialize)]
struct OpenAIStreamChoice {
    delta: OpenAIDelta,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAIDelta {
    content: Option<String>,
    tool_calls: Option<Vec<OpenAIStreamToolCall>>,
}

#[derive(Debug, Deserialize)]
struct OpenAIStreamToolCall {
    id: Option<String>,
    function: Option<OpenAIStreamFunctionCall>,
}

#[derive(Debug, Deserialize)]
struct OpenAIStreamFunctionCall {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OpenAIErrorResponse {
    error: OpenAIErrorDetail,
}

#[derive(Debug, Deserialize)]
struct OpenAIErrorDetail {
    message: String,
}

// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation::GenerationConfig;

    fn test_provider() -> OpenAIProvider {
        OpenAIProvider {
            client: Client::new(),
            api_key: "test-key".to_string(),
            base_url: "https://example.com".to_string(),
        }
    }

    #[test]
    fn build_request_uses_json_object_mode() {
        let provider = test_provider();
        let prompt = Prompt::single(Message::user("hello"));
        let config = GenerationConfig::new().with_json_mode(true);

        let request = provider.build_request(&OpenAIModel::Gpt4o, &prompt, &config, false, None);

        assert!(matches!(
            request.response_format,
            Some(OpenAIResponseFormat::JsonObject)
        ));
    }

    #[test]
    fn build_request_uses_json_schema_mode() {
        let provider = test_provider();
        let prompt = Prompt::single(Message::user("hello"));
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                "name": { "type": "string" }
            },
            "required": ["name"],
            "additionalProperties": false
        });
        let config = GenerationConfig::new().with_json_schema(schema.clone());

        let request = provider.build_request(&OpenAIModel::Gpt4o, &prompt, &config, false, None);

        match request.response_format {
            Some(OpenAIResponseFormat::JsonSchema { json_schema }) => {
                assert_eq!(json_schema.name, "structured_output");
                assert!(json_schema.strict);
                assert_eq!(json_schema.schema, schema);
            }
            _ => panic!("Expected json_schema response format"),
        }
    }

    #[test]
    fn json_schema_takes_precedence_over_json_mode() {
        let provider = test_provider();
        let prompt = Prompt::single(Message::user("hello"));
        let config = GenerationConfig::new()
            .with_json_mode(true)
            .with_json_schema(serde_json::json!({ "type": "object" }));

        let request = provider.build_request(&OpenAIModel::Gpt4o, &prompt, &config, false, None);

        assert!(matches!(
            request.response_format,
            Some(OpenAIResponseFormat::JsonSchema { .. })
        ));
    }

    #[test]
    fn a_replayed_provider_turn_renders_as_text_and_tool_calls() {
        // Catches: a panic, or provider-native blocks leaking into a Chat
        // Completions body, when a turn from the Messages codec is sent here.
        let turn = Message::assistant_with_blocks(vec![
            ContentBlock::ProviderBlock {
                block: serde_json::json!({ "type": "thinking", "thinking": "t", "signature": "s" }),
            },
            ContentBlock::ProviderBlock {
                block: serde_json::json!({ "type": "text", "text": "Checking.", "citations": [] }),
            },
            ContentBlock::ProviderBlock {
                block: serde_json::json!({ "type": "server_tool_use", "id": "s1", "name": "web_search", "input": {} }),
            },
            ContentBlock::ToolUse {
                id: "call_1".to_string(),
                name: "lookup".to_string(),
                input: serde_json::json!({ "key": "a" }),
            },
        ]);
        let request = build_chat_request(
            &Prompt::new(vec![Message::user("Hi."), turn]),
            &GenerationConfig::new(),
            ChatRequestOptions {
                model: "gpt-4o-mini",
                stream: false,
                tool_definitions: None,
                drop_sampling_params: false,
                strict_json_schema: true,
            },
        );
        let body = serde_json::to_value(request).expect("request should serialize");
        assert_eq!(
            body["messages"][1],
            serde_json::json!({
                "role": "assistant",
                "content": [{ "type": "text", "text": "Checking." }],
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "lookup", "arguments": "{\"key\":\"a\"}" }
                }]
            })
        );
    }
}
