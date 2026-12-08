//! Typed readers for provider web search blocks and citations.
//!
//! Server-tool activity reaches you as raw provider JSON: the `block` of a
//! [`WireStreamEvent::ServerToolResult`](crate::wire::WireStreamEvent::ServerToolResult),
//! and the `citations` of a text block's
//! [`WireStreamEvent::TextBlock`](crate::wire::WireStreamEvent::TextBlock)
//! (or of a [`ContentBlock::ProviderBlock`](crate::ContentBlock::ProviderBlock)
//! holding a text block). The raw values are what you send back to the
//! provider, so the SDK keeps them untouched. The helpers here read the parts
//! worth showing a user out of Anthropic's documented web search shapes, which
//! Anthropic-compatible Messages endpoints use too:
//!
//! - a `web_search_tool_result` block, whose `content` is either a list of
//!   `web_search_result` entries or a `web_search_tool_result_error` object;
//! - a `web_search_result_location` citation on a text block.
//!
//! Anything else reads as `None`, so the helpers are safe to call on every
//! result block and every citation. The opaque `encrypted_content` and
//! `encrypted_index` fields exist only to be sent back and are not exposed.
//!
//! # Examples
//!
//! ```
//! use rai_sdk::web_search::{WebSearchCitation, WebSearchOutcome};
//! use serde_json::json;
//!
//! let block = json!({
//!     "type": "web_search_tool_result",
//!     "tool_use_id": "srvtoolu_1",
//!     "content": [{
//!         "type": "web_search_result",
//!         "url": "https://example.com/guide",
//!         "title": "A guide",
//!         "encrypted_content": "opaque",
//!         "page_age": "2 days ago"
//!     }]
//! });
//!
//! let Some(WebSearchOutcome::Results(results)) = WebSearchOutcome::from_result_block(&block)
//! else {
//!     panic!("a result list");
//! };
//! assert_eq!(results[0].url, "https://example.com/guide");
//!
//! let citation = json!({
//!     "type": "web_search_result_location",
//!     "url": "https://example.com/guide",
//!     "title": "A guide",
//!     "cited_text": "The guide says so.",
//!     "encrypted_index": "opaque"
//! });
//! let citation = WebSearchCitation::from_citation(&citation).expect("a web citation");
//! assert_eq!(citation.cited_text.as_deref(), Some("The guide says so."));
//! ```

use serde_json::Value;

const RESULT_BLOCK_TYPE: &str = "web_search_tool_result";
const RESULT_ENTRY_TYPE: &str = "web_search_result";
const CITATION_TYPE: &str = "web_search_result_location";

/// What a `web_search_tool_result` block reported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WebSearchOutcome {
    /// The search ran. Entries without a string `url` are left out.
    Results(Vec<WebSearchResult>),
    /// The search failed, e.g. with `max_uses_exceeded` or `unavailable`.
    Error {
        /// The provider's `error_code`, as sent.
        error_code: String,
    },
}

impl WebSearchOutcome {
    /// Read a `web_search_tool_result` block.
    ///
    /// Returns `None` when `block` is not a `web_search_tool_result`, or when
    /// its `content` is neither a result list nor an error object with a string
    /// `error_code`.
    pub fn from_result_block(block: &Value) -> Option<Self> {
        if block.get("type").and_then(Value::as_str) != Some(RESULT_BLOCK_TYPE) {
            return None;
        }

        match block.get("content")? {
            Value::Array(entries) => Some(Self::Results(
                entries
                    .iter()
                    .filter_map(WebSearchResult::from_entry)
                    .collect(),
            )),
            Value::Object(error) => {
                error
                    .get("error_code")
                    .and_then(Value::as_str)
                    .map(|code| Self::Error {
                        error_code: code.to_string(),
                    })
            }
            _ => None,
        }
    }
}

/// One page a web search returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebSearchResult {
    /// The page URL.
    pub url: String,
    /// The page title, when given.
    pub title: Option<String>,
    /// How old the page is, as the provider phrased it (e.g. `"2 days ago"`).
    pub page_age: Option<String>,
}

impl WebSearchResult {
    fn from_entry(entry: &Value) -> Option<Self> {
        // An entry that names another type is not a search result; one with no
        // type at all is read leniently.
        if entry
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(|kind| kind != RESULT_ENTRY_TYPE)
        {
            return None;
        }
        Some(Self {
            url: entry.get("url")?.as_str()?.to_string(),
            title: string_field(entry, "title"),
            page_age: string_field(entry, "page_age"),
        })
    }
}

/// A `web_search_result_location` citation attached to answer text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebSearchCitation {
    /// URL of the cited page.
    pub url: String,
    /// Title of the cited page, when given.
    pub title: Option<String>,
    /// The passage the answer cites, when given.
    pub cited_text: Option<String>,
}

impl WebSearchCitation {
    /// Read one citation object.
    ///
    /// Returns `Some` only for a `web_search_result_location` with a string
    /// `url`; document citations (`char_location`, `page_location`, and so on)
    /// read as `None`.
    pub fn from_citation(citation: &Value) -> Option<Self> {
        if citation.get("type").and_then(Value::as_str) != Some(CITATION_TYPE) {
            return None;
        }
        Some(Self {
            url: citation.get("url")?.as_str()?.to_string(),
            title: string_field(citation, "title"),
            cited_text: string_field(citation, "cited_text"),
        })
    }
}

fn string_field(value: &Value, key: &str) -> Option<String> {
    value.get(key).and_then(Value::as_str).map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn results_are_read_and_entries_without_a_url_are_skipped() {
        // Catches: a malformed entry aborting the whole list, or a null url
        // turning into an empty-string link.
        let block = json!({
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://example.com/a",
                    "title": "Page A",
                    "encrypted_content": "opaque-a",
                    "page_age": "1 day ago"
                },
                { "type": "web_search_result", "url": null, "title": "No link" },
                { "type": "web_search_result", "title": "Missing link" },
                { "type": "something_else", "url": "https://example.org/x" },
                { "type": "web_search_result", "url": "https://example.org/b" }
            ]
        });

        assert_eq!(
            WebSearchOutcome::from_result_block(&block),
            Some(WebSearchOutcome::Results(vec![
                WebSearchResult {
                    url: "https://example.com/a".to_string(),
                    title: Some("Page A".to_string()),
                    page_age: Some("1 day ago".to_string()),
                },
                WebSearchResult {
                    url: "https://example.org/b".to_string(),
                    title: None,
                    page_age: None,
                },
            ]))
        );
    }

    #[test]
    fn an_error_object_reads_as_an_error_outcome() {
        // Catches: treating the error object like a list and reporting an
        // empty, successful search.
        let block = json!({
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": { "type": "web_search_tool_result_error", "error_code": "max_uses_exceeded" }
        });

        assert_eq!(
            WebSearchOutcome::from_result_block(&block),
            Some(WebSearchOutcome::Error {
                error_code: "max_uses_exceeded".to_string()
            })
        );
    }

    #[test]
    fn other_blocks_are_not_web_search_results() {
        // Catches: reading a web fetch result (same shape family) as a search.
        let fetch = json!({
            "type": "web_fetch_tool_result",
            "tool_use_id": "srvtoolu_2",
            "content": [{ "type": "web_search_result", "url": "https://example.com" }]
        });
        assert_eq!(WebSearchOutcome::from_result_block(&fetch), None);
        assert_eq!(
            WebSearchOutcome::from_result_block(&json!({
                "type": "web_search_tool_result",
                "content": "unexpected"
            })),
            None
        );
    }

    #[test]
    fn only_web_search_citations_are_read() {
        // Catches: document citations being presented as web links.
        let web = json!({
            "type": "web_search_result_location",
            "url": "https://example.com/a",
            "title": "Page A",
            "cited_text": "A quoted passage.",
            "encrypted_index": "opaque"
        });
        assert_eq!(
            WebSearchCitation::from_citation(&web),
            Some(WebSearchCitation {
                url: "https://example.com/a".to_string(),
                title: Some("Page A".to_string()),
                cited_text: Some("A quoted passage.".to_string()),
            })
        );

        for other in [
            json!({ "type": "char_location", "cited_text": "x", "document_index": 0 }),
            json!({ "type": "search_result_location", "url": "https://example.org/doc", "cited_text": "x" }),
            json!({ "type": "page_location", "cited_text": "x", "start_page_number": 1 }),
            json!({ "type": "web_search_result_location", "url": null }),
        ] {
            assert_eq!(WebSearchCitation::from_citation(&other), None, "{other}");
        }
    }
}
