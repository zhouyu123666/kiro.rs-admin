//! 上游元数据事件。
//!
//! Kiro 会通过 `metadataEvent` 报告内容过滤，而不是发送 assistant 文本。

use serde::Deserialize;

use crate::kiro::parser::error::ParseResult;
use crate::kiro::parser::frame::Frame;

use super::base::EventPayload;

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MetadataEvent {
    #[serde(default)]
    pub stop_reason: Option<String>,
    #[serde(default)]
    pub stop_details: StopDetails,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct StopDetails {
    #[serde(default)]
    pub refusal: Option<RefusalDetails>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct RefusalDetails {
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default)]
    pub explanation: Option<String>,
}

impl MetadataEvent {
    /// 上游原生截断类结束原因对应的 Anthropic `stop_reason`。
    ///
    /// 只映射会改变语义的截断信号；`END_TURN` / `TOOL_USE` 等返回 `None`，
    /// 由调用方按已有内容（工具调用等）决定。拒答由 `is_content_filtered` 单独处理。
    pub fn native_truncation_stop_reason(&self) -> Option<&'static str> {
        let reason = self.stop_reason.as_deref()?;
        if reason.eq_ignore_ascii_case("MAX_TOKENS") {
            Some("max_tokens")
        } else if reason.eq_ignore_ascii_case("MODEL_CONTEXT_WINDOW_EXCEEDED") {
            Some("model_context_window_exceeded")
        } else if reason.eq_ignore_ascii_case("STOP_SEQUENCE") {
            Some("stop_sequence")
        } else {
            None
        }
    }

    pub fn is_content_filtered(&self) -> bool {
        self.stop_reason
            .as_deref()
            .is_some_and(|reason| reason.eq_ignore_ascii_case("CONTENT_FILTERED"))
    }

    pub fn refusal_explanation(&self) -> Option<&str> {
        self.stop_details
            .refusal
            .as_ref()
            .and_then(|refusal| refusal.explanation.as_deref())
            .map(str::trim)
            .filter(|explanation| !explanation.is_empty())
    }

    pub fn refusal_category(&self) -> Option<&str> {
        self.stop_details
            .refusal
            .as_ref()
            .and_then(|refusal| refusal.category.as_deref())
            .map(str::trim)
            .filter(|category| !category.is_empty())
    }

    /// 转成 Anthropic 官方的 `stop_details` 对象。
    ///
    /// 只输出 `type` / `category` / `explanation` 三个标准字段；`category` 统一小写
    /// （Kiro 给的是 `CYBER`，官方是 `cyber`）。两个字段都没有时返回 `None`，
    /// 调用方按官方约定输出 `stop_details: null`。
    pub fn anthropic_stop_details(&self) -> Option<serde_json::Value> {
        let category = self.refusal_category();
        let explanation = self.refusal_explanation();
        if category.is_none() && explanation.is_none() {
            return None;
        }

        let mut details = serde_json::Map::new();
        details.insert("type".to_string(), serde_json::json!("refusal"));
        if let Some(category) = category {
            details.insert(
                "category".to_string(),
                serde_json::json!(category.to_ascii_lowercase()),
            );
        }
        if let Some(explanation) = explanation {
            details.insert("explanation".to_string(), serde_json::json!(explanation));
        }
        Some(serde_json::Value::Object(details))
    }

    /// 供日志使用的单行描述，形如 `CYBER: 说明`。
    pub fn refusal_detail(&self) -> String {
        match (self.refusal_category(), self.refusal_explanation()) {
            (Some(category), Some(explanation)) => format!("{category}: {explanation}"),
            (Some(category), None) => category.to_string(),
            (None, Some(explanation)) => explanation.to_string(),
            (None, None) => "no refusal details".to_string(),
        }
    }
}

impl EventPayload for MetadataEvent {
    fn from_frame(frame: &Frame) -> ParseResult<Self> {
        Ok(serde_json::from_slice(&frame.payload)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kiro::parser::header::{HeaderValue, Headers};

    #[test]
    fn parses_content_filtered_refusal() {
        let mut headers = Headers::new();
        headers.insert(
            ":event-type".to_string(),
            HeaderValue::String("metadataEvent".to_string()),
        );
        let frame = Frame {
            headers,
            payload: br#"{"stopDetails":{"refusal":{"category":"CYBER","explanation":"The selected model cannot continue this conversation."}},"stopReason":"CONTENT_FILTERED"}"#.to_vec(),
        };

        let event = MetadataEvent::from_frame(&frame).unwrap();
        assert!(event.is_content_filtered());
        assert_eq!(event.refusal_category(), Some("CYBER"));
        assert_eq!(
            event.refusal_explanation(),
            Some("The selected model cannot continue this conversation.")
        );
    }

    fn metadata(json: &str) -> MetadataEvent {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn anthropic_stop_details_uses_standard_fields_and_lowercase_category() {
        let event = metadata(
            r#"{"stopReason":"CONTENT_FILTERED","stopDetails":{"refusal":{"category":"CYBER","explanation":" blocked ","extra":"x"}}}"#,
        );
        assert_eq!(
            event.anthropic_stop_details(),
            Some(serde_json::json!({
                "type": "refusal",
                "category": "cyber",
                "explanation": "blocked"
            }))
        );
        assert_eq!(event.refusal_detail(), "CYBER: blocked");
    }

    #[test]
    fn anthropic_stop_details_omits_missing_fields() {
        let only_category = metadata(
            r#"{"stopReason":"CONTENT_FILTERED","stopDetails":{"refusal":{"category":"BIO"}}}"#,
        );
        assert_eq!(
            only_category.anthropic_stop_details(),
            Some(serde_json::json!({"type": "refusal", "category": "bio"}))
        );

        let blank = metadata(
            r#"{"stopReason":"CONTENT_FILTERED","stopDetails":{"refusal":{"category":"  ","explanation":""}}}"#,
        );
        assert_eq!(blank.anthropic_stop_details(), None);

        let none = metadata(r#"{"stopReason":"CONTENT_FILTERED"}"#);
        assert_eq!(none.anthropic_stop_details(), None);
        assert_eq!(none.refusal_detail(), "no refusal details");
    }
}
