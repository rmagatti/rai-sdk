//! Provider-executed server tools, replayable provider blocks, and the wire
//! events that carry them, against mock providers.
//!
//! Every replay test drives two real HTTP requests: the first returns a turn,
//! the second sends it back, and the second request's body is asserted exactly.
//! All traffic stays on loopback.
#![cfg(feature = "anthropic")]

mod common;

use common::{
    Script, Step, anthropic_builder, named_event, received_json_bodies, request_count, sse_body,
};
use futures::StreamExt;
use rai_sdk::web_search::WebSearchOutcome;
use rai_sdk::wire::{StreamAccumulator, WireErrorKind, WireStreamEvent};
use rai_sdk::{
    ContentBlock, Error, GenerationConfig, Message, Model, Prompt, ServerToolDefinition,
    ServerToolUsage, ToolCall, ToolDefinition, WIRE_PROTOCOL_VERSION,
    WIRE_PROTOCOL_VERSION_PROVIDER_BLOCKS,
};
use serde_json::{Value, json};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer};

// ── Fixtures ───────────────────────────────────────────────────────────────

fn web_search() -> ServerToolDefinition {
    ServerToolDefinition::new("web_search_20250305")
        .with_field("name", json!("web_search"))
        .with_field("max_uses", json!(3))
}

fn lookup_tool() -> ToolDefinition {
    ToolDefinition {
        name: "lookup".to_string(),
        description: Some("Look up a key".to_string()),
        input_schema: json!({ "type": "object", "properties": { "key": { "type": "string" } } }),
    }
}

fn citation(url: &str, cited_text: &str, encrypted_index: &str) -> Value {
    json!({
        "type": "web_search_result_location",
        "url": url,
        "title": "Mountains of the world",
        "cited_text": cited_text,
        "encrypted_index": encrypted_index
    })
}

/// The six blocks of one mixed assistant turn, in content order: uncited text,
/// a client tool call with an extra field, a server search, its result, cited
/// text, and uncited text right after it.
fn mixed_blocks() -> Vec<Value> {
    vec![
        json!({ "type": "text", "text": "I will check two things." }),
        json!({
            "type": "tool_use", "id": "toolu_a", "name": "lookup",
            "input": { "key": "k2" }, "caller": { "type": "direct" }
        }),
        json!({
            "type": "server_tool_use", "id": "srvtoolu_b", "name": "web_search",
            "input": { "query": "what is the tallest mountain" }
        }),
        json!({
            "type": "web_search_tool_result", "tool_use_id": "srvtoolu_b",
            "content": [{
                "type": "web_search_result",
                "url": "https://example.com/mountains",
                "title": "Mountains of the world",
                "encrypted_content": "enc-content-1",
                "page_age": "2 days ago"
            }]
        }),
        json!({
            "type": "text",
            "text": "The tallest mountain is very tall.",
            "citations": [
                citation("https://example.com/mountains", "Peak heights vary by survey.", "enc-index-1"),
                citation("https://example.org/peaks", "Listed as the highest summit.", "enc-index-2")
            ]
        }),
        json!({ "type": "text", "text": " That is all." }),
    ]
}

fn signed_thinking() -> Value {
    json!({
        "type": "thinking",
        "thinking": "Weigh the two sources.",
        "signature": "sig-abc123=="
    })
}

fn message_response(content: Vec<Value>, stop_reason: &str) -> Value {
    json!({
        "content": content,
        "stop_reason": stop_reason,
        "usage": { "input_tokens": 10, "output_tokens": 5 }
    })
}

fn ev(name: &str, payload: Value) -> String {
    named_event(name, payload)
}

fn message_start() -> String {
    ev(
        "message_start",
        json!({ "type": "message_start", "message": { "usage": { "input_tokens": 10, "output_tokens": 0 } } }),
    )
}

fn block_start(index: u32, block: Value) -> String {
    ev(
        "content_block_start",
        json!({ "type": "content_block_start", "index": index, "content_block": block }),
    )
}

fn block_delta(index: u32, delta: Value) -> String {
    ev(
        "content_block_delta",
        json!({ "type": "content_block_delta", "index": index, "delta": delta }),
    )
}

fn block_stop(index: u32) -> String {
    ev(
        "content_block_stop",
        json!({ "type": "content_block_stop", "index": index }),
    )
}

fn text_delta(index: u32, text: &str) -> String {
    block_delta(index, json!({ "type": "text_delta", "text": text }))
}

fn json_delta(index: u32, partial: &str) -> String {
    block_delta(
        index,
        json!({ "type": "input_json_delta", "partial_json": partial }),
    )
}

fn citations_delta(index: u32, citation: Value) -> String {
    block_delta(
        index,
        json!({ "type": "citations_delta", "citation": citation }),
    )
}

fn message_delta(stop_reason: &str, usage: Value) -> String {
    ev(
        "message_delta",
        json!({
            "type": "message_delta",
            "delta": { "stop_reason": stop_reason, "stop_sequence": null },
            "usage": usage
        }),
    )
}

fn message_stop() -> String {
    ev("message_stop", json!({ "type": "message_stop" }))
}

/// The mixed turn as Anthropic streams it, ending with `stop_reason`.
fn mixed_stream_events(stop_reason: &str) -> Vec<String> {
    let blocks = mixed_blocks();
    vec![
        message_start(),
        block_start(0, json!({ "type": "text", "text": "" })),
        text_delta(0, "I will check "),
        text_delta(0, "two things."),
        block_stop(0),
        block_start(
            1,
            json!({
                "type": "tool_use", "id": "toolu_a", "name": "lookup",
                "input": {}, "caller": { "type": "direct" }
            }),
        ),
        json_delta(1, "{\"key\":"),
        json_delta(1, "\"k2\"}"),
        block_stop(1),
        block_start(
            2,
            json!({ "type": "server_tool_use", "id": "srvtoolu_b", "name": "web_search", "input": {} }),
        ),
        json_delta(2, "{\"query\":\"what is the "),
        json_delta(2, "tallest mountain\"}"),
        block_stop(2),
        block_start(3, blocks[3].clone()),
        block_stop(3),
        block_start(4, json!({ "type": "text", "text": "" })),
        text_delta(4, "The tallest mountain "),
        citations_delta(4, blocks[4]["citations"][0].clone()),
        text_delta(4, "is very tall."),
        citations_delta(4, blocks[4]["citations"][1].clone()),
        block_stop(4),
        block_start(5, json!({ "type": "text", "text": "" })),
        text_delta(5, " That is all."),
        block_stop(5),
        message_delta(
            stop_reason,
            json!({ "output_tokens": 40, "server_tool_use": { "web_search_requests": 1 } }),
        ),
        message_stop(),
    ]
}

fn body_of(events: &[String]) -> String {
    sse_body(&events.iter().map(String::as_str).collect::<Vec<_>>())
}

/// A mock that answers the first request with `first` and every later one
/// with a short final answer.
async fn two_step_server(first: Step) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/messages"))
        .respond_with(Script::new(vec![
            first,
            Step::ok(message_response(
                vec![json!({ "type": "text", "text": "Done." })],
                "end_turn",
            )),
        ]))
        .mount(&server)
        .await;
    server
}

fn client(server: &MockServer) -> rai_sdk::Client<rai_sdk::client::ModelReady> {
    anthropic_builder(&server.uri())
        .model(Model::claude_sonnet_46())
        .build()
        .expect("client should build")
}

async fn collect_wire<S>(stream: S) -> Vec<WireStreamEvent>
where
    S: futures::Stream<Item = WireStreamEvent>,
{
    let mut stream = Box::pin(stream);
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event);
    }
    events
}

fn tags(events: &[WireStreamEvent]) -> Vec<&'static str> {
    events.iter().map(WireStreamEvent::tag).collect()
}

fn the_question() -> Message {
    Message::user("What is the tallest mountain?")
}

/// The assistant message a replaying request must send for `blocks`.
fn assistant_body(blocks: Vec<Value>) -> Value {
    json!({ "role": "assistant", "content": blocks })
}

// ── Request shape ──────────────────────────────────────────────────────────

#[tokio::test]
async fn server_tools_go_first_and_the_tool_breakpoint_stays_on_the_last_function_tool() {
    // Catches: server tools rendered after function tools, or taking the
    // prompt-caching breakpoint away from the last function tool.
    let server = two_step_server(Step::ok(message_response(
        vec![json!({ "type": "text", "text": "Hi." })],
        "end_turn",
    )))
    .await;
    let second = ToolDefinition {
        name: "second".to_string(),
        description: None,
        input_schema: json!({ "type": "object" }),
    };

    client(&server)
        .request()
        .config(GenerationConfig::new().with_prompt_caching(true))
        .server_tools([web_search()])
        .tool_definitions([lookup_tool(), second])
        .prompt("Hello")
        .generate_once()
        .await
        .expect("request should succeed");

    let bodies = received_json_bodies(&server).await;
    assert_eq!(
        bodies[0]["tools"],
        json!([
            { "type": "web_search_20250305", "name": "web_search", "max_uses": 3 },
            {
                "name": "lookup",
                "description": "Look up a key",
                "input_schema": { "type": "object", "properties": { "key": { "type": "string" } } }
            },
            {
                "name": "second",
                "input_schema": { "type": "object" },
                "cache_control": { "type": "ephemeral" }
            }
        ])
    );
}

#[tokio::test]
async fn a_type_key_among_server_tool_fields_is_rejected_before_sending() {
    // Catches: a definition whose "type" field silently overrides (or
    // duplicates) the tool type in the serialized request.
    let server = two_step_server(Step::ok(message_response(vec![], "end_turn"))).await;
    for tool in [
        web_search().with_field("type", json!("something_else")),
        ServerToolDefinition::new("  "),
    ] {
        let error = client(&server)
            .request()
            .server_tools([tool])
            .prompt("Hello")
            .generate_once()
            .await
            .expect_err("an invalid server tool must be rejected");
        assert!(matches!(error, Error::InvalidRequest(_)), "{error:?}");
    }
    assert_eq!(request_count(&server).await, 0);
}

#[cfg(feature = "openai")]
#[tokio::test]
async fn chat_completions_codecs_refuse_server_tools_instead_of_dropping_them() {
    // Catches: a Chat Completions request going out without the server tools
    // the caller asked for.
    let server = MockServer::start().await;
    let openai = common::openai_builder(&server.uri())
        .model(Model::gpt4o_mini())
        .build()
        .expect("client should build");
    let error = openai
        .request()
        .server_tools([web_search()])
        .prompt("Hello")
        .generate_once()
        .await
        .expect_err("server tools must be refused");
    assert!(
        matches!(&error, Error::InvalidRequest(message) if message.contains("does not currently encode hosted (server) tools")),
        "{error:?}"
    );

    let compatible = common::openai_compatible_builder(&server.uri())
        .model(Model::openai_compatible("local-model"))
        .build()
        .expect("client should build");
    let error = compatible
        .request()
        .server_tools([web_search()])
        .prompt("Hello")
        .stream_wire_events()
        .await
        .err()
        .expect("server tools must be refused");
    assert!(matches!(error, Error::InvalidRequest(_)), "{error:?}");
    assert_eq!(request_count(&server).await, 0);
}

#[cfg(feature = "openrouter")]
#[tokio::test]
async fn the_openrouter_chat_codec_refuses_server_tools() {
    // Catches: the OpenRouter Chat Completions path dropping server tools.
    let server = MockServer::start().await;
    let client = common::openrouter_builder(&server.uri())
        .model(Model::openrouter_auto())
        .build()
        .expect("client should build");
    let error = client
        .request()
        .server_tools([web_search()])
        .prompt("Hello")
        .generate_once()
        .await
        .expect_err("server tools must be refused");
    assert!(matches!(error, Error::InvalidRequest(_)), "{error:?}");
    assert_eq!(request_count(&server).await, 0);
}

// ── Replay: non-streaming ──────────────────────────────────────────────────

#[tokio::test]
async fn a_mixed_non_streaming_turn_replays_block_for_block_in_the_next_request() {
    // Catches: tool_use moved to the end, extra fields (caller) dropped, text
    // flattened so citations and encrypted fields are lost, or adjacent text
    // blocks merged so their citations swap.
    let server = two_step_server(Step::ok(message_response(mixed_blocks(), "tool_use"))).await;
    let client = client(&server);

    let response = client
        .request()
        .server_tools([web_search()])
        .tool_definition(lookup_tool())
        .prompt(the_question())
        .generate_once()
        .await
        .expect("first request should succeed");
    let assistant = response.messages[0].clone();
    assert_eq!(
        assistant.tool_calls,
        vec![ToolCall {
            id: "toolu_a".to_string(),
            name: "lookup".to_string(),
            arguments: json!({ "key": "k2" }),
        }]
    );
    assert_eq!(
        response.text(),
        "I will check two things.The tallest mountain is very tall. That is all."
    );

    client
        .request()
        .server_tools([web_search()])
        .tool_definition(lookup_tool())
        .prompt(vec![
            the_question(),
            assistant,
            Message::tool("k2 is 8611 m", "toolu_a"),
        ])
        .generate_once()
        .await
        .expect("second request should succeed");

    let bodies = received_json_bodies(&server).await;
    assert_eq!(
        bodies[1]["messages"],
        json!([
            { "role": "user", "content": "What is the tallest mountain?" },
            assistant_body(mixed_blocks()),
            {
                "role": "user",
                "content": [{ "type": "tool_result", "tool_use_id": "toolu_a", "content": "k2 is 8611 m" }]
            }
        ])
    );
}

#[tokio::test]
async fn a_paused_turn_with_signed_thinking_continues_verbatim() {
    // Catches: thinking or its signature dropped or altered on a pause_turn
    // continuation, or a user message slipped in after the paused turn.
    let blocks = vec![
        signed_thinking(),
        json!({ "type": "redacted_thinking", "data": "redacted-data-xyz" }),
        mixed_blocks()[2].clone(),
        mixed_blocks()[3].clone(),
        mixed_blocks()[4].clone(),
    ];
    let server = two_step_server(Step::ok(message_response(blocks.clone(), "pause_turn"))).await;
    let client = client(&server);

    let response = client
        .request()
        .server_tools([web_search()])
        .prompt(the_question())
        .generate_once()
        .await
        .expect("first request should succeed");
    assert_eq!(response.finish_reason.as_deref(), Some("pause_turn"));
    assert_eq!(response.text(), "The tallest mountain is very tall.");

    client
        .request()
        .server_tools([web_search()])
        .prompt(vec![the_question(), response.messages[0].clone()])
        .generate_once()
        .await
        .expect("continuation should succeed");

    let bodies = received_json_bodies(&server).await;
    assert_eq!(
        bodies[1]["messages"],
        json!([
            { "role": "user", "content": "What is the tallest mountain?" },
            assistant_body(blocks)
        ])
    );
}

#[tokio::test]
async fn a_plain_text_response_keeps_its_old_shape() {
    // Catches: every response turning into a block message.
    let server = two_step_server(Step::ok(message_response(
        vec![json!({ "type": "text", "text": "Hi." })],
        "end_turn",
    )))
    .await;
    let response = client(&server)
        .request()
        .prompt("Hello")
        .generate_once()
        .await
        .expect("request should succeed");
    assert_eq!(response.messages[0], Message::assistant("Hi."));
}

// ── Replay: streaming ──────────────────────────────────────────────────────

#[tokio::test]
async fn a_mixed_streamed_turn_yields_ordered_events_and_replays_exactly() {
    // Catches: events out of order, block events missing, citations tied to
    // the wrong passage, or a streamed turn that cannot be sent back as is.
    let server = two_step_server(Step::sse(body_of(&mixed_stream_events("tool_use")))).await;
    let client = client(&server);

    let events = collect_wire(
        client
            .request()
            .server_tools([web_search()])
            .tool_definition(lookup_tool())
            .prompt(the_question())
            .stream_wire_events()
            .await
            .expect("stream should open"),
    )
    .await;

    assert_eq!(
        tags(&events),
        vec![
            "message_start",
            "text_delta",
            "text_delta",
            "text_block",
            "tool_call_start",
            "tool_call_delta",
            "tool_call_delta",
            "tool_use_block",
            "server_tool_call",
            "server_tool_result",
            "text_delta",
            "text_delta",
            "text_block",
            "text_delta",
            "text_block",
            "tool_call_end",
            "usage",
            "message_stop",
        ]
    );
    assert!(matches!(
        &events[0],
        WireStreamEvent::MessageStart { protocol_version, .. }
            if *protocol_version == WIRE_PROTOCOL_VERSION_PROVIDER_BLOCKS
    ));
    assert!(matches!(
        &events[8],
        WireStreamEvent::ServerToolCall { index: 2, id, name, input, .. }
            if id == "srvtoolu_b" && name == "web_search"
                && *input == json!({ "query": "what is the tallest mountain" })
    ));
    let WireStreamEvent::ServerToolResult { block, .. } = &events[9] else {
        panic!("expected a server tool result: {:?}", events[9]);
    };
    assert_eq!(block, &mixed_blocks()[3]);
    assert!(matches!(
        WebSearchOutcome::from_result_block(block),
        Some(WebSearchOutcome::Results(results)) if results[0].url == "https://example.com/mountains"
    ));
    assert!(matches!(
        &events[15],
        WireStreamEvent::ToolCallEnd { id, arguments, .. }
            if id == "toolu_a" && arguments == "{\"key\":\"k2\"}"
    ));
    let WireStreamEvent::Usage { usage } = &events[16] else {
        panic!("expected usage: {:?}", events[16]);
    };
    assert_eq!(
        usage.server_tool_use,
        Some(ServerToolUsage {
            web_search_requests: Some(1),
            web_fetch_requests: None,
        })
    );

    // A consumer builds the turn from the block events, in index order...
    let consumer_blocks: Vec<ContentBlock> = events
        .iter()
        .filter_map(|event| match event {
            WireStreamEvent::TextBlock { block, .. }
            | WireStreamEvent::ToolUseBlock { block, .. }
            | WireStreamEvent::ServerToolCall { block, .. }
            | WireStreamEvent::ServerToolResult { block, .. }
            | WireStreamEvent::OpaqueBlock { block, .. } => Some(ContentBlock::ProviderBlock {
                block: block.clone(),
            }),
            _ => None,
        })
        .collect();
    let consumer_turn = Message::assistant_with_blocks(consumer_blocks);
    // ...and the accumulator rebuilds the very same message.
    let accumulated = StreamAccumulator::accumulate(futures::stream::iter(events.clone()))
        .await
        .expect("stream was well formed");
    assert_eq!(accumulated.messages[0], consumer_turn);
    assert_eq!(consumer_turn.tool_calls.len(), 1);
    assert_eq!(consumer_turn.tool_calls[0].id, "toolu_a");

    client
        .request()
        .server_tools([web_search()])
        .tool_definition(lookup_tool())
        .prompt(vec![
            the_question(),
            consumer_turn,
            Message::tool("k2 is 8611 m", "toolu_a"),
        ])
        .generate_once()
        .await
        .expect("second request should succeed");
    let bodies = received_json_bodies(&server).await;
    assert_eq!(bodies[1]["messages"][1], assistant_body(mixed_blocks()));
}

#[tokio::test]
async fn a_streamed_pause_turn_is_continued_with_the_turn_as_the_final_message() {
    // Catches: pause_turn not reaching the client, or the continuation
    // altering the paused turn.
    let server = two_step_server(Step::sse(body_of(&mixed_stream_events("pause_turn")))).await;
    let client = client(&server);
    let events = collect_wire(
        client
            .request()
            .server_tools([web_search()])
            .tool_definition(lookup_tool())
            .prompt(the_question())
            .stream_wire_events()
            .await
            .expect("stream should open"),
    )
    .await;
    assert!(matches!(
        events.last(),
        Some(WireStreamEvent::MessageStop { finish_reason }) if finish_reason.as_deref() == Some("pause_turn")
    ));
    let paused = StreamAccumulator::accumulate(futures::stream::iter(events))
        .await
        .expect("stream was well formed");

    client
        .request()
        .server_tools([web_search()])
        .tool_definition(lookup_tool())
        .prompt(vec![the_question(), paused.messages[0].clone()])
        .generate_once()
        .await
        .expect("continuation should succeed");
    let bodies = received_json_bodies(&server).await;
    assert_eq!(
        bodies[1]["messages"],
        json!([
            { "role": "user", "content": "What is the tallest mountain?" },
            assistant_body(mixed_blocks())
        ])
    );
}

#[tokio::test]
async fn streamed_signed_thinking_is_replayed_in_place_and_never_surfaced() {
    // Catches: thinking deltas leaking into text or tool arguments, the
    // signature lost, or the thinking block moved out of place.
    let events = vec![
        message_start(),
        block_start(
            0,
            json!({ "type": "thinking", "thinking": "", "signature": "" }),
        ),
        block_delta(
            0,
            json!({ "type": "thinking_delta", "thinking": "Weigh the two " }),
        ),
        block_delta(
            0,
            json!({ "type": "thinking_delta", "thinking": "sources." }),
        ),
        // A stray input fragment inside thinking must not reach any tool call.
        json_delta(0, "{\"leak\":true}"),
        block_delta(
            0,
            json!({ "type": "signature_delta", "signature": "sig-abc123==" }),
        ),
        block_stop(0),
        block_start(1, json!({ "type": "text", "text": "" })),
        text_delta(1, "Checking."),
        block_stop(1),
        block_start(
            2,
            json!({ "type": "tool_use", "id": "toolu_a", "name": "lookup", "input": {} }),
        ),
        json_delta(2, "{\"key\":\"k2\"}"),
        block_stop(2),
        message_delta("tool_use", json!({ "output_tokens": 9 })),
        message_stop(),
    ];
    let server = two_step_server(Step::sse(body_of(&events))).await;
    let client = client(&server);
    let wire = collect_wire(
        client
            .request()
            .provider_blocks(true)
            .tool_definition(lookup_tool())
            .prompt(the_question())
            .stream_wire_events()
            .await
            .expect("stream should open"),
    )
    .await;

    let text: String = wire
        .iter()
        .filter_map(|event| match event {
            WireStreamEvent::TextDelta { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "Checking.");
    assert!(wire.iter().all(|event| !matches!(
        event,
        WireStreamEvent::ToolCallDelta { arguments, .. } if arguments.contains("leak")
    )));
    assert!(!format!("{wire:?}").contains("sig-abc123"));

    let turn = StreamAccumulator::accumulate(futures::stream::iter(wire))
        .await
        .expect("stream was well formed")
        .messages[0]
        .clone();
    client
        .request()
        .tool_definition(lookup_tool())
        .prompt(vec![
            the_question(),
            turn,
            Message::tool("k2 is 8611 m", "toolu_a"),
        ])
        .generate_once()
        .await
        .expect("tool round should succeed");

    let bodies = received_json_bodies(&server).await;
    assert_eq!(
        bodies[1]["messages"][1],
        assistant_body(vec![
            signed_thinking(),
            json!({ "type": "text", "text": "Checking." }),
            json!({ "type": "tool_use", "id": "toolu_a", "name": "lookup", "input": { "key": "k2" } }),
        ])
    );
}

#[tokio::test]
async fn a_server_tool_call_does_not_take_a_client_tool_calls_arguments() {
    // Catches: input fragments attributed to whichever tool call came last
    // (the parser used to never clear the current tool id).
    let events = vec![
        message_start(),
        block_start(
            0,
            json!({ "type": "server_tool_use", "id": "srvtoolu_b", "name": "web_search", "input": {} }),
        ),
        json_delta(0, "{\"query\":\"peaks\"}"),
        block_stop(0),
        block_start(1, json!({ "type": "text", "text": "" })),
        // A fragment addressed to a non-tool block goes nowhere.
        json_delta(1, "{\"stray\":1}"),
        text_delta(1, "Next."),
        block_stop(1),
        block_start(
            2,
            json!({ "type": "tool_use", "id": "toolu_a", "name": "lookup", "input": {} }),
        ),
        json_delta(2, "{\"key\":"),
        json_delta(2, "\"k2\"}"),
        block_stop(2),
        message_delta("tool_use", json!({ "output_tokens": 9 })),
        message_stop(),
    ];
    let server = two_step_server(Step::sse(body_of(&events))).await;
    let wire = collect_wire(
        client(&server)
            .request()
            .server_tools([web_search()])
            .tool_definition(lookup_tool())
            .prompt(the_question())
            .stream_wire_events()
            .await
            .expect("stream should open"),
    )
    .await;

    let client_fragments: Vec<&str> = wire
        .iter()
        .filter_map(|event| match event {
            WireStreamEvent::ToolCallDelta { id, arguments } => {
                assert_eq!(id, "toolu_a");
                Some(arguments.as_str())
            }
            _ => None,
        })
        .collect();
    assert_eq!(client_fragments, vec!["{\"key\":", "\"k2\"}"]);
    assert!(wire.iter().any(|event| matches!(
        event,
        WireStreamEvent::ServerToolCall { input, .. } if *input == json!({ "query": "peaks" })
    )));
}

#[tokio::test]
async fn a_search_error_object_passes_through_verbatim() {
    // Catches: the error-object form of a result being dropped or read as an
    // empty result list.
    let error_block = json!({
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_b",
        "content": { "type": "web_search_tool_result_error", "error_code": "max_uses_exceeded" }
    });
    let events = vec![
        message_start(),
        block_start(
            0,
            json!({ "type": "server_tool_use", "id": "srvtoolu_b", "name": "web_search", "input": {} }),
        ),
        block_stop(0),
        block_start(1, error_block.clone()),
        block_stop(1),
        message_delta(
            "end_turn",
            json!({ "output_tokens": 1, "server_tool_use": null }),
        ),
        message_stop(),
    ];
    let server = two_step_server(Step::sse(body_of(&events))).await;
    let wire = collect_wire(
        client(&server)
            .request()
            .server_tools([web_search()])
            .prompt(the_question())
            .stream_wire_events()
            .await
            .expect("stream should open"),
    )
    .await;

    // No input was streamed, so the call's input is `{}`.
    assert!(wire.iter().any(|event| matches!(
        event,
        WireStreamEvent::ServerToolCall { input, .. } if *input == json!({})
    )));
    let block = wire
        .iter()
        .find_map(|event| match event {
            WireStreamEvent::ServerToolResult { block, .. } => Some(block.clone()),
            _ => None,
        })
        .expect("a result event");
    assert_eq!(block, error_block);
    assert_eq!(
        WebSearchOutcome::from_result_block(&block),
        Some(WebSearchOutcome::Error {
            error_code: "max_uses_exceeded".to_string()
        })
    );
    // A null server_tool_use count reads as absent, not as an error.
    let usage = wire
        .iter()
        .find_map(|event| match event {
            WireStreamEvent::Usage { usage } => Some(usage.clone()),
            _ => None,
        })
        .expect("usage");
    assert_eq!(usage.server_tool_use, None);
    assert_eq!(usage.completion_tokens, Some(1));
}

// ── Compatibility without the opt-in ───────────────────────────────────────

#[tokio::test]
async fn without_the_opt_in_a_stream_carries_exactly_the_version_1_events() {
    // Catches: provider-block events (or a higher protocol version) reaching
    // clients that never asked for them and cannot parse them.
    let events = vec![
        message_start(),
        block_start(0, json!({ "type": "text", "text": "" })),
        text_delta(0, "Looking."),
        block_stop(0),
        block_start(
            1,
            json!({ "type": "tool_use", "id": "toolu_a", "name": "lookup", "input": {} }),
        ),
        json_delta(1, "{\"key\":\"k2\"}"),
        block_stop(1),
        message_delta("tool_use", json!({ "output_tokens": 9 })),
        message_stop(),
    ];
    let server = two_step_server(Step::sse(body_of(&events))).await;
    let wire = collect_wire(
        client(&server)
            .request()
            .tool_definition(lookup_tool())
            .prompt(the_question())
            .stream_wire_events()
            .await
            .expect("stream should open"),
    )
    .await;

    let payloads: Vec<Value> = wire
        .iter()
        .map(|event| serde_json::to_value(event).expect("event should serialize"))
        .collect();
    assert_eq!(
        payloads,
        vec![
            json!({ "type": "message_start", "protocol_version": WIRE_PROTOCOL_VERSION, "model": "claude-sonnet-4-6", "provider": "anthropic" }),
            json!({ "type": "text_delta", "text": "Looking." }),
            json!({ "type": "tool_call_start", "id": "toolu_a", "name": "lookup" }),
            json!({ "type": "tool_call_delta", "id": "toolu_a", "arguments": "{\"key\":\"k2\"}" }),
            json!({ "type": "tool_call_end", "id": "toolu_a", "name": "lookup", "arguments": "{\"key\":\"k2\"}" }),
            json!({ "type": "usage", "usage": { "prompt_tokens": 10, "completion_tokens": 9, "total_tokens": 19 } }),
            json!({ "type": "message_stop", "finish_reason": "tool_use" }),
        ]
    );
    const VERSION_1_TAGS: [&str; 10] = [
        "message_start",
        "text_delta",
        "tool_call_start",
        "tool_call_delta",
        "tool_call_end",
        "tool_result",
        "usage",
        "message_stop",
        "turn_complete",
        "error",
    ];
    assert!(tags(&wire).iter().all(|tag| VERSION_1_TAGS.contains(tag)));
    assert_eq!(WIRE_PROTOCOL_VERSION, 1);
}

// ── Truncated streams ──────────────────────────────────────────────────────

async fn truncated_stream_ends_in(events: Vec<String>) -> WireStreamEvent {
    let server = two_step_server(Step::sse(body_of(&events))).await;
    let wire = collect_wire(
        client(&server)
            .request()
            .server_tools([web_search()])
            .prompt(the_question())
            .stream_wire_events()
            .await
            .expect("stream should open"),
    )
    .await;
    assert!(
        !wire
            .iter()
            .any(|event| matches!(event, WireStreamEvent::MessageStop { .. })),
        "a cut-off stream must not report success: {:?}",
        tags(&wire)
    );
    wire.last().cloned().expect("at least one event")
}

fn assert_incomplete(last: WireStreamEvent) {
    assert!(
        matches!(&last, WireStreamEvent::Error { error } if error.kind == WireErrorKind::IncompleteStream),
        "{last:?}"
    );
}

#[tokio::test]
async fn eof_inside_a_server_tool_call_is_an_incomplete_stream() {
    // Catches: a stream cut off mid search reading as an empty success.
    assert_incomplete(
        truncated_stream_ends_in(vec![
            message_start(),
            block_start(
                0,
                json!({ "type": "server_tool_use", "id": "srvtoolu_b", "name": "web_search", "input": {} }),
            ),
            json_delta(0, "{\"query\":\"what is"),
        ])
        .await,
    );
}

#[tokio::test]
async fn eof_after_a_result_without_message_stop_is_an_incomplete_stream() {
    // Catches: missing end-of-message evidence accepted as a finished turn.
    let blocks = mixed_blocks();
    assert_incomplete(
        truncated_stream_ends_in(vec![
            message_start(),
            block_start(
                0,
                json!({ "type": "server_tool_use", "id": "srvtoolu_b", "name": "web_search", "input": {} }),
            ),
            block_stop(0),
            block_start(1, blocks[3].clone()),
            block_stop(1),
        ])
        .await,
    );
}

#[tokio::test]
async fn eof_inside_a_cited_text_block_is_an_incomplete_stream() {
    // Catches: half a cited passage passing for a complete answer.
    assert_incomplete(
        truncated_stream_ends_in(vec![
            message_start(),
            block_start(0, json!({ "type": "text", "text": "" })),
            text_delta(0, "The tallest "),
            citations_delta(
                0,
                citation("https://example.com/mountains", "tall", "enc-index-1"),
            ),
        ])
        .await,
    );
}

#[tokio::test]
async fn eof_after_the_stop_reason_without_message_stop_is_an_incomplete_stream() {
    // Catches: the provider parser accepting a stream whose end-of-message
    // event never arrived, even though a stop reason did.
    assert_incomplete(
        truncated_stream_ends_in(vec![
            message_start(),
            block_start(0, json!({ "type": "text", "text": "" })),
            text_delta(0, "Done."),
            block_stop(0),
            message_delta("end_turn", json!({ "output_tokens": 1 })),
        ])
        .await,
    );
}

#[tokio::test]
async fn a_delta_for_an_unknown_block_is_rejected_when_blocks_are_replayed() {
    // Catches: fragments for a block that never started being silently
    // dropped or attached elsewhere in a turn meant for replay.
    let last = truncated_stream_ends_in(vec![
        message_start(),
        block_start(0, json!({ "type": "text", "text": "" })),
        text_delta(7, "orphan"),
        block_stop(0),
        message_delta("end_turn", json!({ "output_tokens": 1 })),
        message_stop(),
    ])
    .await;
    assert!(
        matches!(&last, WireStreamEvent::Error { error } if error.kind == WireErrorKind::Stream),
        "{last:?}"
    );
}

// ── Byte-level chunking ────────────────────────────────────────────────────

#[tokio::test]
async fn multibyte_characters_split_across_chunks_survive_intact() {
    // Catches: lossy UTF-8 decoding per network chunk turning a split
    // character into U+FFFD in text, citation URLs or titles.
    let cited = json!({
        "type": "web_search_result_location",
        "url": "https://example.com/caf\u{e9}",
        "title": "Cr\u{e8}me br\u{fb}l\u{e9}e",
        "cited_text": "na\u{ef}ve",
        "encrypted_index": "enc-index-1"
    });
    let events = vec![
        message_start(),
        block_start(0, json!({ "type": "text", "text": "" })),
        text_delta(0, "Caf\u{e9} \u{fc}ber"),
        citations_delta(0, cited.clone()),
        block_stop(0),
        block_start(1, json!({ "type": "text", "text": "" })),
        text_delta(1, " \u{1f3d4}\u{fe0f} peak"),
        block_stop(1),
        message_delta("end_turn", json!({ "output_tokens": 3 })),
        message_stop(),
    ];
    let body = body_of(&events).into_bytes();
    // Cut inside every multi-byte character: right after each lead byte.
    let mut parts = Vec::new();
    let mut start = 0;
    for (position, byte) in body.iter().enumerate() {
        if *byte >= 0xC0 {
            parts.push(body[start..=position].to_vec());
            start = position + 1;
        }
    }
    parts.push(body[start..].to_vec());
    assert!(parts.len() > 6, "the body should be cut many times");

    let server = common::split_sse_bytes(parts).await;
    let client = anthropic_builder(server.base_url())
        .model(Model::claude_sonnet_46())
        .build()
        .expect("client should build");
    let wire = collect_wire(
        client
            .request()
            .provider_blocks(true)
            .prompt(the_question())
            .stream_wire_events()
            .await
            .expect("stream should open"),
    )
    .await;

    let blocks: Vec<Value> = wire
        .iter()
        .filter_map(|event| match event {
            WireStreamEvent::TextBlock { block, .. } => Some(block.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        blocks,
        vec![
            json!({ "type": "text", "text": "Caf\u{e9} \u{fc}ber", "citations": [cited] }),
            json!({ "type": "text", "text": " \u{1f3d4}\u{fe0f} peak" }),
        ]
    );
    let text: String = wire
        .iter()
        .filter_map(|event| match event {
            WireStreamEvent::TextDelta { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "Caf\u{e9} \u{fc}ber \u{1f3d4}\u{fe0f} peak");
}

// ── Logs ───────────────────────────────────────────────────────────────────

#[test]
fn debug_output_of_messages_and_events_never_shows_provider_block_contents() {
    // Catches: signatures, redacted data, encrypted fields or cited text
    // reaching logs through Debug.
    let mut blocks: Vec<ContentBlock> = mixed_blocks()
        .into_iter()
        .map(|block| ContentBlock::ProviderBlock { block })
        .collect();
    blocks.insert(
        0,
        ContentBlock::ProviderBlock {
            block: signed_thinking(),
        },
    );
    blocks.push(ContentBlock::ProviderBlock {
        block: json!({ "type": "redacted_thinking", "data": "redacted-data-xyz" }),
    });
    let message = Message::assistant_with_blocks(blocks);
    let events = [
        WireStreamEvent::OpaqueBlock {
            index: 0,
            block: signed_thinking(),
        },
        WireStreamEvent::TextBlock {
            index: 4,
            block: mixed_blocks()[4].clone(),
        },
        WireStreamEvent::ServerToolResult {
            index: 3,
            tool_use_id: "srvtoolu_b".to_string(),
            block: mixed_blocks()[3].clone(),
        },
    ];
    let printed = format!(
        "{:?} {:?} {:?}",
        message,
        Prompt::single(message.clone()),
        events
    );
    for secret in [
        "sig-abc123",
        "redacted-data-xyz",
        "enc-content-1",
        "enc-index-1",
        "Peak heights vary",
        "Weigh the two",
    ] {
        assert!(!printed.contains(secret), "Debug leaks {secret:?}");
    }
}
