//! 流式响应处理模块
//!
//! 实现 Kiro → Anthropic 流式响应转换和 SSE 状态管理

use std::collections::HashMap;

use serde_json::json;
use uuid::Uuid;

use crate::kiro::model::events::Event;

/// 上游内容过滤拒答对应的 Anthropic `stop_reason`。
pub(crate) const REFUSAL_STOP_REASON: &str = "refusal";

const TOOL_USE_XML_PREFIX: &str = "<tool_use";
const TOOL_USE_XML_CLOSE: &str = "</tool_use>";

/// 跨 chunk 过滤字面 `<tool_use ...>...</tool_use>` XML 泄漏（见
/// [`crate::kiro::model::events::strip_tool_use_xml_leaks`] 的语义）。
///
/// 流式下一个 `<tool_use>` 块可能跨多个 chunk，故用状态机：`stripping` 表示已进入
/// 一个未闭合的 `<tool_use>`，持续吞字直到遇到 `</tool_use>`；chunk 末尾若残留可能是
/// `<tool_use` 前缀的后缀，则缓冲到下个 chunk 再判定。
#[derive(Debug, Default)]
struct ToolUseXmlLeakFilter {
    buffer: String,
    stripping: bool,
}

impl ToolUseXmlLeakFilter {
    fn filter(&mut self, content: &str) -> String {
        self.buffer.push_str(content);
        let mut out = String::with_capacity(self.buffer.len());
        let mut rest = self.buffer.as_str();

        loop {
            if self.stripping {
                if let Some(close_start) = rest.find(TOOL_USE_XML_CLOSE) {
                    rest = &rest[close_start + TOOL_USE_XML_CLOSE.len()..];
                    self.stripping = false;
                    continue;
                }
                // 仍未闭合：丢弃已吞内容，但保留末尾可能是 `</tool_use>` 前缀的后缀，
                // 以正确处理闭合标签被切分到多个 chunk 的情形。
                let keep = longest_prefix_suffix(rest, TOOL_USE_XML_CLOSE);
                self.buffer = rest[rest.len() - keep..].to_string();
                return out;
            }

            let Some(start) = rest.find(TOOL_USE_XML_PREFIX) else {
                // 无 `<tool_use`：全部输出，但保留末尾可能是 `<tool_use` 前缀的后缀。
                let keep = longest_prefix_suffix(rest, TOOL_USE_XML_PREFIX);
                let emit_len = rest.len().saturating_sub(keep);
                out.push_str(&rest[..emit_len]);
                self.buffer = rest[emit_len..].to_string();
                return out;
            };

            out.push_str(&rest[..start]);
            let after_start = &rest[start..];
            let Some(open_end) = after_start.find('>') else {
                // 开标签尚未见到 `>`：可能是真标签的开头 → 进入 stripping 缓冲等闭合；
                // 否则原样输出 `<tool_use` 继续。
                if is_potential_tool_use_tag_start(after_start) {
                    self.stripping = true;
                    self.buffer.clear();
                    return out;
                }
                out.push_str(&after_start[..TOOL_USE_XML_PREFIX.len()]);
                rest = &after_start[TOOL_USE_XML_PREFIX.len()..];
                continue;
            };

            let tag_head = &after_start[..open_end];
            if !tag_head
                .get(TOOL_USE_XML_PREFIX.len()..)
                .is_some_and(|suffix| suffix.is_empty() || suffix.starts_with(char::is_whitespace))
            {
                // 形似但非真标签（如 `<tool_user>`）：保留 `<tool_use` 继续扫描。
                out.push_str(&after_start[..TOOL_USE_XML_PREFIX.len()]);
                rest = &after_start[TOOL_USE_XML_PREFIX.len()..];
                continue;
            }

            let after_open = &after_start[open_end + 1..];
            if let Some(close_start) = after_open.find(TOOL_USE_XML_CLOSE) {
                rest = &after_open[close_start + TOOL_USE_XML_CLOSE.len()..];
            } else {
                // 开标签完整但闭合未到：进入 stripping，保留末尾可能是 `</tool_use>`
                // 前缀的后缀（处理闭合标签被切分到多个 chunk）。
                self.stripping = true;
                let keep = longest_prefix_suffix(after_open, TOOL_USE_XML_CLOSE);
                self.buffer = after_open[after_open.len() - keep..].to_string();
                return out;
            }
        }
    }

    /// 收尾：对残留缓冲做一次性剥离（截断的未闭合块会被丢弃）。
    fn finish(&mut self) -> String {
        self.stripping = false;
        let remaining = std::mem::take(&mut self.buffer);
        if remaining.is_empty() {
            String::new()
        } else {
            crate::kiro::model::events::strip_tool_use_xml_leaks(&remaining)
        }
    }
}

/// `s` 是否可能是 `<tool_use` 真标签的开头（用于开标签尚未闭合时的跨 chunk 判定）。
fn is_potential_tool_use_tag_start(s: &str) -> bool {
    TOOL_USE_XML_PREFIX.starts_with(s)
        || s.get(TOOL_USE_XML_PREFIX.len()..)
            .is_some_and(|suffix| suffix.is_empty() || suffix.starts_with(char::is_whitespace))
}

/// 返回 `s` 末尾「恰好是 `needle` 某个前缀」的最长长度（chunk 边界保留用）。
/// 用于把可能被切断的 `<tool_use` / `</tool_use>` 标签保留到下个 chunk 再判定。
fn longest_prefix_suffix(s: &str, needle: &str) -> usize {
    let max = s.len().min(needle.len().saturating_sub(1));
    for len in (1..=max).rev() {
        if s.is_char_boundary(s.len() - len) && needle.starts_with(&s[s.len() - len..]) {
            return len;
        }
    }
    0
}

/// 找到小于等于目标位置的最近有效UTF-8字符边界
///
/// UTF-8字符可能占用1-4个字节，直接按字节位置切片可能会切在多字节字符中间导致panic。
/// 这个函数从目标位置向前搜索，找到最近的有效字符边界。
fn find_char_boundary(s: &str, target: usize) -> usize {
    if target >= s.len() {
        return s.len();
    }
    if target == 0 {
        return 0;
    }
    // 从目标位置向前搜索有效的字符边界
    let mut pos = target;
    while pos > 0 && !s.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

/// 需要跳过的包裹字符
///
/// 当 thinking 标签被这些字符包裹时，认为是在引用标签而非真正的标签：
/// - 反引号 (`)：行内代码
/// - 双引号 (")：字符串
/// - 单引号 (')：字符串
const QUOTE_CHARS: &[u8] = &[
    b'`', b'"', b'\'', b'\\', b'#', b'!', b'@', b'$', b'%', b'^', b'&', b'*', b'(', b')', b'-',
    b'_', b'=', b'+', b'[', b']', b'{', b'}', b';', b':', b'<', b'>', b',', b'.', b'?', b'/',
];

/// 检查指定位置的字符是否是引用字符
fn is_quote_char(buffer: &str, pos: usize) -> bool {
    buffer
        .as_bytes()
        .get(pos)
        .map(|c| QUOTE_CHARS.contains(c))
        .unwrap_or(false)
}

/// 查找真正的 thinking 结束标签（不被引用字符包裹，且后面有双换行符）
///
/// 当模型在思考过程中提到 `</thinking>` 时，通常会用反引号、引号等包裹，
/// 或者在同一行有其他内容（如"关于 </thinking> 标签"）。
/// 这个函数会跳过这些情况，只返回真正的结束标签位置。
///
/// 跳过的情况：
/// - 被引用字符包裹（反引号、引号等）
/// - 后面没有双换行符（真正的结束标签后面会有 `\n\n`）
/// - 标签在缓冲区末尾（流式处理时需要等待更多内容）
///
/// # 参数
/// - `buffer`: 要搜索的字符串
///
/// # 返回值
/// - `Some(pos)`: 真正的结束标签的起始位置
/// - `None`: 没有找到真正的结束标签
fn find_real_thinking_end_tag(buffer: &str) -> Option<usize> {
    const TAG: &str = "</thinking>";
    let mut search_start = 0;

    while let Some(pos) = buffer[search_start..].find(TAG) {
        let absolute_pos = search_start + pos;

        // 检查前面是否有引用字符
        let has_quote_before = absolute_pos > 0 && is_quote_char(buffer, absolute_pos - 1);

        // 检查后面是否有引用字符
        let after_pos = absolute_pos + TAG.len();
        let has_quote_after = is_quote_char(buffer, after_pos);

        // 如果被引用字符包裹，跳过
        if has_quote_before || has_quote_after {
            search_start = absolute_pos + 1;
            continue;
        }

        // 检查后面的内容
        let after_content = &buffer[after_pos..];

        // 如果标签后面内容不足以判断是否有双换行符，等待更多内容
        if after_content.len() < 2 {
            return None;
        }

        // 真正的 thinking 结束标签后面会有双换行符 `\n\n`
        if after_content.starts_with("\n\n") {
            return Some(absolute_pos);
        }

        // 不是双换行符，跳过继续搜索
        search_start = absolute_pos + 1;
    }

    None
}

/// 查找缓冲区末尾的 thinking 结束标签（允许末尾只有空白字符）
///
/// 用于“边界事件”场景：例如 thinking 结束后立刻进入 tool_use，或流结束，
/// 此时 `</thinking>` 后面可能没有 `\n\n`，但结束标签依然应被识别并过滤。
///
/// 约束：只有当 `</thinking>` 之后全部都是空白字符时才认为是结束标签，
/// 以避免在 thinking 内容中提到 `</thinking>`（非结束标签）时误判。
fn find_real_thinking_end_tag_at_buffer_end(buffer: &str) -> Option<usize> {
    const TAG: &str = "</thinking>";
    let mut search_start = 0;

    while let Some(pos) = buffer[search_start..].find(TAG) {
        let absolute_pos = search_start + pos;

        // 检查前面是否有引用字符
        let has_quote_before = absolute_pos > 0 && is_quote_char(buffer, absolute_pos - 1);

        // 检查后面是否有引用字符
        let after_pos = absolute_pos + TAG.len();
        let has_quote_after = is_quote_char(buffer, after_pos);

        if has_quote_before || has_quote_after {
            search_start = absolute_pos + 1;
            continue;
        }

        // 只有当标签后面全部是空白字符时才认定为结束标签
        if buffer[after_pos..].trim().is_empty() {
            return Some(absolute_pos);
        }

        search_start = absolute_pos + 1;
    }

    None
}

/// 查找真正的 thinking 开始标签（不被引用字符包裹）
///
/// 与 `find_real_thinking_end_tag` 类似，跳过被引用字符包裹的开始标签。
fn find_real_thinking_start_tag(buffer: &str) -> Option<usize> {
    const TAG: &str = "<thinking>";
    let mut search_start = 0;

    while let Some(pos) = buffer[search_start..].find(TAG) {
        let absolute_pos = search_start + pos;

        // 检查前面是否有引用字符
        let has_quote_before = absolute_pos > 0 && is_quote_char(buffer, absolute_pos - 1);

        // 检查后面是否有引用字符
        let after_pos = absolute_pos + TAG.len();
        let has_quote_after = is_quote_char(buffer, after_pos);

        // 如果不被引用字符包裹，则是真正的开始标签
        if !has_quote_before && !has_quote_after {
            return Some(absolute_pos);
        }

        // 继续搜索下一个匹配
        search_start = absolute_pos + 1;
    }

    None
}

/// 检查 `name_pos`（指向标签名首字母）的前面是否构成合法的开标签起始，
/// 兼容裸写法 `<tag` 和带命名空间前缀的写法 `<prefix:tag`。
///
/// 返回 `Some(lt_pos)`（指向 `<` 的字节位置）表示合法；`None` 表示不是标签。
fn open_tag_lt_pos(buffer: &str, name_pos: usize) -> Option<usize> {
    let bytes = buffer.as_bytes();
    if name_pos == 0 {
        return None;
    }
    let prev = bytes[name_pos - 1];
    if prev == b'<' {
        return Some(name_pos - 1);
    }
    // 形如 `<prefix:tag`：name 前面是 ':'，再往前是一段标识符，再往前是 '<'
    if prev == b':' {
        let i = name_pos - 1; // 指向 ':'
        let mut j = i; // 标识符左边界扫描
        while j > 0 && {
            let c = bytes[j - 1];
            c.is_ascii_alphanumeric() || c == b'_'
        } {
            j -= 1;
        }
        // 标识符非空，且其左边是 '<'
        if j < i && j > 0 && bytes[j - 1] == b'<' {
            return Some(j - 1);
        }
    }
    None
}

/// 查找未被引用字符包裹的 invoke 开标签，返回指向 `<` 的字节位置
///
/// 兼容裸 `<invoke ...>` 与带命名空间前缀 `<prefix:invoke ...>` 两种写法。
/// 复用 `is_quote_char`：若 `<` 前紧贴反引号/引号等包裹字符，视为引用，跳过。
fn find_invoke_start(buffer: &str) -> Option<usize> {
    let mut search = 0;
    while let Some(rel) = buffer[search..].find("invoke") {
        let name_pos = search + rel;
        if let Some(lt) = open_tag_lt_pos(buffer, name_pos) {
            // 标签名后必须是边界字符（空白或 '>'），避免误匹配 invoked 之类
            let after = name_pos + "invoke".len();
            let next_ok = buffer.as_bytes().get(after).map_or(true, |c| {
                c.is_ascii_whitespace() || *c == b'>' || *c == b'/'
            });
            let has_quote_before = lt > 0 && is_quote_char(buffer, lt - 1);
            if next_ok && !has_quote_before {
                return Some(lt);
            }
        }
        search = name_pos + "invoke".len();
    }
    None
}

/// 从 `start` 之后查找第一个 invoke 闭标签，返回结束位置（exclusive，含闭标签）
///
/// 兼容裸 `</invoke>` 与带前缀 `</prefix:invoke>`。找不到返回 `None`（块还没到齐）。
fn find_invoke_block_end(buffer: &str, start: usize) -> Option<usize> {
    // 块 A 的边界 = 下一个 `<invoke` 开标签（即下一个块 B 的起点），没有则到 buffer 结尾。
    // 这样连发 burst（A 紧跟 B）时，A 的搜索区间被 B 的开标签卡住，绝不会吃进 B。
    let boundary = match find_next_invoke_open(buffer, start) {
        Some(p) => p,
        None => buffer.len(),
    };
    // 在 [start, boundary) 区间里取【最后一个】 `</invoke>` 作为真闭合。
    // 贪婪取最后一个 → patch 正文里出现的字面 `</invoke>` 不会导致提前截断；
    // 区间被下一个块开标签卡住 → 不会跨块误合并。
    find_last_invoke_close(buffer, start, boundary)
}

/// 从 `start` 之后查找下一个真正的 `<invoke`（或 `<prefix:invoke`）开标签的字节位置。
/// 跳过 `start` 处当前块自身的开标签。
fn find_next_invoke_open(buffer: &str, start: usize) -> Option<usize> {
    // 先跳过当前块的开标签：从 start 之后第一个 '>' 之后开始找。
    let after_open = match buffer[start..].find('>') {
        Some(rel) => start + rel + 1,
        None => return None,
    };
    // 注意：不能复用 find_invoke_start——它对 `<` 前是 `>`（引用字符）的情况会拒绝，
    // 而连发 burst 里 B 的 `<invoke` 恰好紧跟在 A 的 `</invoke>` 的 `>` 后面。
    // 这里只认结构：`<invoke` 或 `<prefix:invoke`，开标签名后须是空白/`>`/`/` 边界。
    let region = &buffer[after_open..];
    let mut search = 0usize;
    while let Some(rel) = region[search..].find("invoke") {
        let name_pos = search + rel;
        if let Some(lt) = open_tag_lt_pos(region, name_pos) {
            let after = name_pos + "invoke".len();
            let next_ok = region.as_bytes().get(after).map_or(true, |c| {
                c.is_ascii_whitespace() || *c == b'>' || *c == b'/'
            });
            if next_ok {
                return Some(after_open + lt);
            }
        }
        search = name_pos + "invoke".len();
    }
    None
}

/// 在 `[from, boundary)` 区间内查找最后一个 `</invoke>` / `</prefix:invoke>` 的结束位置
/// （exclusive，含闭标签）。找不到返回 `None`（块还没到齐）。
fn find_last_invoke_close(buffer: &str, from: usize, boundary: usize) -> Option<usize> {
    let region_end = boundary.min(buffer.len());
    if from >= region_end {
        return None;
    }
    let region = &buffer[from..region_end];
    let bytes = region.as_bytes();
    let mut search = 0usize;
    let mut last: Option<usize> = None;
    while let Some(rel) = region[search..].find("invoke>") {
        let name_pos = search + rel;
        // '</invoke>' 形式
        if name_pos >= 2 && &region[name_pos - 2..name_pos] == "</" {
            last = Some(from + name_pos + "invoke>".len());
        } else if name_pos >= 1 && bytes[name_pos - 1] == b':' {
            // '</prefix:invoke>' 形式
            let mut j = name_pos - 1; // ':'
            while j > 0 && {
                let c = bytes[j - 1];
                c.is_ascii_alphanumeric() || c == b'_'
            } {
                j -= 1;
            }
            if j >= 2 && &region[j - 2..j] == "</" {
                last = Some(from + name_pos + "invoke>".len());
            }
        }
        search = name_pos + "invoke>".len();
    }
    last
}

/// 从标签字符串中抠出 `name="..."` 的值（取第一个匹配）
fn extract_name_attr(tag: &str) -> Option<String> {
    let needle = "name=\"";
    let rel = tag.find(needle)?;
    let start = rel + needle.len();
    let end_rel = tag[start..].find('"')?;
    Some(tag[start..start + end_rel].to_string())
}

/// 解析一个完整 invoke 块，抠出 (tool_name, input_json_string)
///
/// - tool name 来自 invoke 开标签的 `name="..."`（兼容 antml: 前缀）
/// - 参数为零个或多个 `<parameter name="K">V</parameter>`（兼容前缀）
/// - 参数值取到下一个参数开标签前的**最后一个** `</parameter>` 为界（贪婪），
///   允许多行 / 含 `<` / 中文 / 含字面 `</parameter>`（P0-1 修复）
/// - 用 serde_json 拼成 object（值都是字符串，自动转义）
/// - 无合法 name 或拼不出合法 JSON 返回 `None`
fn parse_invoke_block(block: &str) -> Option<(String, String)> {
    // invoke 开标签 = 块开头到第一个 '>'
    let open_end = block.find('>')?;
    let open_tag = &block[..=open_end];
    let tool_name = extract_name_attr(open_tag)?;
    if tool_name.is_empty() {
        return None;
    }

    let mut map = serde_json::Map::new();
    let body = &block[open_end + 1..];
    let mut cursor = 0usize;
    while let Some(rel) = body[cursor..].find("parameter name=\"") {
        let name_kw = cursor + rel;
        // 确认是真正的 '<parameter' 或 '<prefix:parameter' 开标签
        // name_kw 指向 'parameter'，往前应是 '<' 或 '<prefix:'
        // 确认是真正的开标签（'<parameter' / '<prefix:parameter'）；仅用于校验，不需要位置值
        if open_tag_lt_pos(body, name_kw).is_none() {
            cursor = name_kw + "parameter".len();
            continue;
        }
        // 找该参数开标签的 '>'
        let tag_gt = match body[name_kw..].find('>') {
            Some(r) => name_kw + r,
            None => break, // 开标签未闭合，停止
        };
        let param_open_tag = &body[name_kw..tag_gt + 1];
        // 从 'parameter name="..."' 抠 key（剥掉前缀干扰：直接找 name="）
        let key = match extract_name_attr(param_open_tag) {
            Some(k) => k,
            None => {
                cursor = tag_gt + 1;
                continue;
            }
        };
        // 参数值取到 </parameter>（兼容前缀）为界。find_param_close 较贵，只调一次，
        // 同时复用 (闭标签起始, 闭标签结束) 两个值：起始用于切值，结束用于推进游标。
        let val_start = tag_gt + 1;
        let (close_start, close_end) = match find_param_close(body, val_start) {
            Some(pair) => pair,
            None => break, // 值未闭合，停止
        };
        let value = &body[val_start..close_start];
        map.insert(key, serde_json::Value::String(value.to_string()));
        // 推进到闭标签之后
        cursor = close_end;
    }

    let obj = serde_json::Value::Object(map);
    let s = serde_json::to_string(&obj).ok()?;
    Some((tool_name, s))
}

/// 从 `from` 开始查找第一个 parameter 闭标签，返回 (起始位置, 结束位置 exclusive)
///
/// 兼容裸 `</parameter>` 与带前缀 `</prefix:parameter>`。
fn find_param_close(body: &str, from: usize) -> Option<(usize, usize)> {
    // P0-1：参数值（尤其 apply_patch 的 patch 正文）可能含字面 `</parameter>`。
    // 朴素「取第一个 </parameter>」会把值截断。改成「贪婪取边界内最后一个 </parameter>」：
    // 边界 = 下一个 `<parameter name="` 开标签（多参数场景），没有则到 body 结尾。
    // 这样：① 单参数（含 apply_patch）取到真正的最后一个闭合，内容里的字面闭合不误伤；
    //      ② 多参数仍按下一个参数开标签正确切分。
    // 局限（已诚实标注）：若参数值里同时含字面 `<parameter name="`，边界判定会偏早；
    // 实测 apply_patch 正文极少出现该字面串，可接受。
    let boundary = match find_next_param_open(body, from) {
        Some(p) => p,
        None => body.len(),
    };
    let region = &body[from..boundary];
    let kw = "parameter>";
    let mut last: Option<(usize, usize)> = None;
    let mut search = 0usize;
    let bytes = region.as_bytes();
    while let Some(rel) = region[search..].find(kw) {
        let name_pos = search + rel;
        // '</parameter>' 形式
        if name_pos >= 2 && &region[name_pos - 2..name_pos] == "</" {
            last = Some((from + name_pos - 2, from + name_pos + kw.len()));
        } else if name_pos >= 1 && bytes[name_pos - 1] == b':' {
            // '</prefix:parameter>' 形式
            let mut j = name_pos - 1; // ':'
            while j > 0 && {
                let c = bytes[j - 1];
                c.is_ascii_alphanumeric() || c == b'_'
            } {
                j -= 1;
            }
            if j >= 2 && &region[j - 2..j] == "</" {
                last = Some((from + j - 2, from + name_pos + kw.len()));
            }
        }
        search = name_pos + kw.len();
    }
    last
}

/// 从 `from` 开始查找下一个 `<parameter name="`（或 `<prefix:parameter name="`）开标签的字节位置。
/// 用于 `find_param_close` 的贪婪边界：当前参数值最多吃到下一个参数开标签之前。
fn find_next_param_open(body: &str, from: usize) -> Option<usize> {
    let mut search = from;
    while let Some(rel) = body[search..].find("parameter name=\"") {
        let kw_pos = search + rel;
        // 必须是真正的开标签：'parameter' 前面是 '<' 或 '<prefix:'
        if let Some(lt) = open_tag_lt_pos(body, kw_pos) {
            return Some(lt);
        }
        search = kw_pos + "parameter".len();
    }
    None
}

/// 剥掉块前文本尾部的独立 stray token 行（单独一行的 `call` 或 `count`）
///
/// 实测里 `<invoke>` 前常出现一行裸 `call`/`count`，需要从块前叙述文本里剥掉，
/// 避免泄漏给客户端。只剥“尾部、且独占一行”的 stray token，前面的正常叙述保留。
/// 已实测到的 stray token 集合：Opus 长上下文退化时，泄漏的 `<invoke>` 前常有一行裸的
/// `call` / `count` / `card` / `course` / `court`。集合形式便于以后扩充。
const STRAY_INVOKE_TOKENS: &[&str] = &["call", "count", "card", "course", "court"];

/// 复读熔断阈值：同一个短原子行连续重复出现超过这么多次，判定为模型退化复读死循环。
///
/// 正常工具调用前最多出现 1 个引导词行（偶有 2~3），普通思考也不应把同一个短 token
/// 连续输出几十次；32 既给正常输出留出余量，又能在退化输出扩大前止血。
const REPEAT_GUARD_TRIP_THRESHOLD: u32 = 32;

/// 参与通用复读检测的单行最大字节数。
///
/// 只检测短原子行，避免把合法的长代码行或自然语言段落误判为复读；`33`、`call`、
/// `count` 等退化输出都属于这一类。
const REPEAT_GUARD_MAX_CANDIDATE_BYTES: usize = 128;

fn is_repeat_guard_candidate(line: &str) -> bool {
    let line = line.trim();
    if line.is_empty() {
        return false;
    }

    STRAY_INVOKE_TOKENS.contains(&line)
        || (line.len() <= REPEAT_GUARD_MAX_CANDIDATE_BYTES
            && line
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-')))
}

/// 对已完整的整段普通文本做一次性复读熔断。
///
/// 规则与流式版一致：同一个短原子行连续作为独占一行重复超过
/// `REPEAT_GUARD_TRIP_THRESHOLD` 次，判定为模型退化复读，**从超阈值处截断**，
/// 丢弃其后的全部复读垃圾（断雪球、不灌历史）。阈值内的少量引导词重复原样保留。
fn collapse_plain_repeated_short_line_floods(text: &str) -> std::borrow::Cow<'_, str> {
    let mut last_line = "";
    let mut run: u32 = 0;
    let mut cut_at: Option<usize> = None;
    let mut offset = 0usize;
    for segment in text.split_inclusive('\n') {
        let line = segment.trim();
        if is_repeat_guard_candidate(line) {
            if line == last_line {
                run += 1;
            } else {
                last_line = line;
                run = 1;
            }
            if run >= REPEAT_GUARD_TRIP_THRESHOLD {
                // 从「本段（这一行）开头」截断：保留阈值内已累计的内容。
                cut_at = Some(offset);
                break;
            }
        } else if !line.is_empty() {
            last_line = line;
            run = 0;
        }
        offset += segment.len();
    }
    match cut_at {
        Some(pos) => std::borrow::Cow::Owned(text[..pos].to_string()),
        None => std::borrow::Cow::Borrowed(text),
    }
}

/// 折叠复读内容，但保留结构化 `<invoke>` 工具参数原文。
///
/// 工具参数本身可能合法地包含大量相同短行（例如 patch 中连续的 `33`），因此复读保护
/// 只作用于 invoke 块外的 assistant 文本。未闭合的 invoke 会按普通文本交给上层现有的
/// 截断 / 错误处理逻辑，不擅自丢弃其内容。
pub(crate) fn collapse_repeated_short_line_floods(text: &str) -> std::borrow::Cow<'_, str> {
    let mut cursor = 0;
    let mut output = String::new();
    let mut saw_invoke = false;

    loop {
        let rest = &text[cursor..];
        let Some(start) = find_invoke_start(rest) else {
            let collapsed = collapse_plain_repeated_short_line_floods(rest);
            if !saw_invoke && matches!(collapsed, std::borrow::Cow::Borrowed(_)) {
                return collapsed;
            }
            output.push_str(&collapsed);
            break;
        };

        let collapsed_prefix = collapse_plain_repeated_short_line_floods(&rest[..start]);
        if !saw_invoke && matches!(collapsed_prefix, std::borrow::Cow::Borrowed(_)) {
            output.push_str(&rest[..start]);
        } else {
            output.push_str(&collapsed_prefix);
        }

        let Some(end) = find_invoke_block_end(rest, start) else {
            // 未闭合块不做通用复读折叠，避免破坏参数或改变现有错误语义。
            output.push_str(&rest[start..]);
            break;
        };

        output.push_str(&rest[start..end]);
        cursor += end;
        saw_invoke = true;
    }

    std::borrow::Cow::Owned(output)
}

fn strip_trailing_stray_tokens(before: &str) -> &str {
    let mut end = before.len();
    loop {
        let bytes = before.as_bytes();
        // 先跳过尾部的换行符，定位“最后一行”的真实结束位置
        let mut e = end;
        while e > 0 && (bytes[e - 1] == b'\n' || bytes[e - 1] == b'\r') {
            e -= 1;
        }
        let line_start = before[..e].rfind('\n').map(|p| p + 1).unwrap_or(0);
        let last_line = before[line_start..e].trim();
        // Opus 长上下文退化时，泄漏的 <invoke> 前常有一个孤立的 stray token 行。
        // 实测样本里出现过 call / count / card 三种；用集合便于以后扩充。
        if STRAY_INVOKE_TOKENS.contains(&last_line) {
            // 只剥 stray token 行本身，【保留】前一行末尾的换行符。
            // 旧实现用 line_start - 1 把前一行的换行也吞掉，会把前面的叙述正文和
            // 后续 <invoke> 挤到同一行，导致 invoke_looks_like_real_leak 的“行首”判定
            // 失败、漏捞真泄漏（narrative\ncall\n<invoke>）。改成 end = line_start：
            //   "some text\ncall" -> "some text\n"（行首信号保留）
            //   "call"（无前导正文）-> ""（line_start==0）
            end = line_start;
            if end == 0 {
                return "";
            }
        } else {
            break;
        }
    }
    &before[..end]
}

/// 判定一个 `<invoke>` 块到底像“真泄漏的工具调用”还是“正文里讨论的文本”
///
/// 实测真泄漏的 `<invoke>` 都出现在**行首**（前面是流的开头、或上一行已经换行结束），
/// 而正文讨论里的 `<invoke>` 一般**嵌在一句话中间**——前面同一行还有普通文字。
///
/// 判定规则（输入 `before` 是 `<invoke>` 之前、已剥过 stray token 的文本）：
/// - `before` 为空（`<invoke>` 在流开头）→ 像真泄漏，抓。
/// - `before` 去掉尾部空格/制表符后以换行结尾（`<invoke>` 独占新行）→ 抓。
/// - 否则（同一行前面还有非空白正文）→ 像讨论文本，不抓。
///
/// 注意：这里的“尾部空白”只剥行内空白（空格 / 制表符），不剥换行；
/// 换行结尾才是“另起一行”的信号。
fn invoke_looks_like_real_leak(before: &str) -> bool {
    // 剥掉尾部的行内空白（空格 / 制表符），但保留换行
    let trimmed = before.trim_end_matches([' ', '\t']);
    // 行首：要么前面什么都没有，要么上一行已经以换行结束
    trimmed.is_empty() || trimmed.ends_with('\n') || trimmed.ends_with('\r')
}

/// 推进「代码围栏」奇偶状态，对切分到多个 chunk 的 ``` 分隔符鲁棒。
///
/// 只在遇到换行符时才对「已重组的完整行」判定是否为围栏行（行首去空白后以 ``` 开头）。
/// 未遇换行的尾部留在 `partial` 里，等后续 chunk 拼齐——所以即使 ``` 被切成
/// `` `` `` + `` ` `` 两个 chunk，重组成完整行后仍能正确翻转 `open`。
///
/// 返回值仅在内部使用；主要副作用是更新 `open` 与 `partial`。
fn advance_code_fence_state(open: &mut bool, partial: &mut String, text: &str) {
    for ch in text.chars() {
        if ch == '\n' {
            if partial.trim_start().starts_with("```") {
                *open = !*open;
            }
            partial.clear();
        } else {
            partial.push(ch);
        }
    }
}

/// 纯函数：在不改动真实状态的前提下，试算「把 `text` 走完之后围栏是否打开」。
/// 用于 drain 决策处判断某个 `<invoke>` 是否落在围栏内。
fn fence_open_after(open: bool, partial: &str, text: &str) -> bool {
    let mut o = open;
    let mut p = partial.to_string();
    advance_code_fence_state(&mut o, &mut p, text);
    // 还要考虑：partial 里残留的「未换行行」如果本身已经是 ``` 开头，
    // 它在遇到换行前不算翻转（保守：只有完整行才翻转）。这里返回已翻转的 o。
    o
}

/// 计算缓冲区末尾“可能是部分 `<invoke` 开标签前缀”的字节数，需要保留等待更多内容
///
/// 例如缓冲区以 `<inv` / `<` / `<i` 结尾时，可能是被切碎的 invoke 开标签，
/// 保留这段尾巴等下一个 chunk 拼齐，避免把半个标签当文本吐出去。
fn partial_invoke_tag_suffix_len(buf: &str) -> usize {
    // 任何形如 `<...`（最后一个 '<' 之后没有 '>'）的尾巴都可能是部分开标签
    if let Some(lt) = buf.rfind('<') {
        if !buf[lt..].contains('>') {
            return buf.len() - lt;
        }
    }
    0
}

/// 查找**最后一个**满足 [`find_real_thinking_end_tag`] 条件的结束标签。
///
/// 上游在 thinking 结束后不会再产生结束标签，因此整段文本里最后一个满足条件的
/// 候选才是真实边界；取第一个会在 thinking 内部裸提及 `</thinking>` 且其后恰好
/// 跟 `\n\n` 时于提及处截断，把剩余 thinking 连同一个字面标签漏进正文。
///
/// 仅用于非流式路径——那里整段文本已完整。流式路径无法采用“最后一个”语义：
/// 收到第一个候选时还不知道后面是否有第二个，要判定就必须缓冲到流结束，
/// 那会牺牲 thinking 的增量输出。
fn find_last_real_thinking_end_tag(buffer: &str) -> Option<usize> {
    let mut last = None;
    let mut search_from = 0;

    while let Some(rel) = find_real_thinking_end_tag(&buffer[search_from..]) {
        let absolute = search_from + rel;
        last = Some(absolute);
        search_from = absolute + "</thinking>".len();
        if search_from >= buffer.len() {
            break;
        }
    }

    last
}

/// 从完整文本中提取 thinking 块（用于非流式响应）
///
/// 使用与流式处理相同的标签检测逻辑（引用字符过滤），确保一致性。
/// 非流式场景下文本已完整，无需处理跨 chunk 分割问题。
///
/// 结束标签取**最后一个**满足条件的候选（见 [`find_last_real_thinking_end_tag`]），
/// 因此 thinking 内部裸提及 `</thinking>` 不会导致截断。这与流式路径存在细微差异：
/// 流式只能取第一个满足条件的候选。
///
/// # 返回值
/// - `(Some(thinking_content), remaining_text)` — 检测到有效 thinking 块
/// - `(None, original_text)` — 未检测到，原样返回
pub(crate) fn extract_thinking_from_complete_text(text: &str) -> (Option<String>, String) {
    let start_pos = match find_real_thinking_start_tag(text) {
        Some(pos) => pos,
        None => return (None, text.to_string()),
    };

    let before = &text[..start_pos];
    let after_open = &text[start_pos + "<thinking>".len()..];

    // 查找结束标签：优先匹配带 \n\n 后缀的（取最后一个），退而使用末尾匹配
    let (thinking_raw, text_after) =
        if let Some(end_pos) = find_last_real_thinking_end_tag(after_open) {
            (
                &after_open[..end_pos],
                &after_open[end_pos + "</thinking>\n\n".len()..],
            )
        } else if let Some(end_pos) = find_real_thinking_end_tag_at_buffer_end(after_open) {
            let after_tag = end_pos + "</thinking>".len();
            (&after_open[..end_pos], after_open[after_tag..].trim_start())
        } else {
            // 找不到有效的结束标签，不做提取
            return (None, text.to_string());
        };

    // 剥离开头的换行符（与流式处理一致：模型输出 <thinking>\n）
    let thinking_content = thinking_raw.strip_prefix('\n').unwrap_or(thinking_raw);

    // 组装剩余文本：跳过纯空白的 before 部分
    let mut remaining = String::new();
    if !before.trim().is_empty() {
        remaining.push_str(before);
    }
    remaining.push_str(text_after);

    if thinking_content.is_empty() {
        (None, remaining)
    } else {
        (Some(thinking_content.to_string()), remaining)
    }
}

/// 一次性（非流式 / 整段已完整）把 assistant 文本切成 Anthropic content block 序列，
/// 把混在文本里的字面 `<invoke name="...">...</invoke>` 工具调用捞回成结构化 `tool_use`。
///
/// 复用与流式 `drain_invoke_sniff_buffer` **完全相同**的安全判定，避免误抓正文里讨论的命令：
///   ① 行首判定 `invoke_looks_like_real_leak`（块前去 stray token 后须在行首）
///   ② 代码围栏判定 `fence_open_after`（被 ``` 包裹的展示文本不捞）
///   ③ 工具表硬护栏 `known_tool_names`（解析出的工具名必须是本次请求声明的工具）
/// 任一不满足 → 该 `<invoke>` 块当普通文本原样保留。
///
/// 与流式版本的区别：这里输入是**已完整**的整段文本，所以不需要 hold 缓冲、
/// 部分开标签、`MAX_INVOKE_HOLD_BYTES` 那套增量逻辑——直接线性扫描即可。
///
/// 返回的 content block 形态与调用方现有约定一致：
///   - 文本：`{"type":"text","text": "..."}`
///   - 工具：`{"type":"tool_use","id":"toolu_...","name":"...","input": {...}}`
/// 文本块按需合并相邻片段；空文本片段不产出。`input` 解析失败时 fall back 成 `{}`。
///
/// `tool_name_map`（短名 → 原始名）用于把捞回的工具名还原成客户端可识别的原始名，
/// 经统一入口 `CompletedToolUse::from_kiro`；映射为空或命中失败时按原名返回。
pub(crate) fn extract_invoke_content_blocks(
    text: &str,
    known_tool_names: &std::collections::HashSet<String>,
    tool_name_map: &std::collections::HashMap<String, String>,
) -> Vec<serde_json::Value> {
    // 🛑 块级复读熔断：先把模型退化的「同一短 token 连续复读」截断，
    // 再做 invoke 嗅探。覆盖 web_search loop（99.9% 真实流量）这条非流式路径。
    let collapsed = collapse_repeated_short_line_floods(text);
    let text: &str = &collapsed;
    let mut blocks: Vec<serde_json::Value> = Vec::new();
    let mut pending_text = String::new();
    // 围栏奇偶状态：跨「已吐出的文本」累进，确保 ``` 跨片段也能正确判定。
    let mut fence_open = false;
    let mut fence_partial = String::new();

    let push_text = |blocks: &mut Vec<serde_json::Value>, pending: &mut String| {
        if !pending.is_empty() {
            blocks.push(serde_json::json!({"type": "text", "text": pending.clone()}));
            pending.clear();
        }
    };

    let mut rest = text;
    loop {
        let start = match find_invoke_start(rest) {
            Some(s) => s,
            None => {
                pending_text.push_str(rest);
                break;
            }
        };
        let end = match find_invoke_block_end(rest, start) {
            Some(e) => e,
            None => {
                // 块没闭合（整段已完整仍未见 </invoke>）→ 不是干净的工具调用，整段当文本。
                pending_text.push_str(rest);
                break;
            }
        };

        let before = &rest[..start];
        let stripped_before = strip_trailing_stray_tokens(before);
        // ③ 围栏：在「块之前的文本」走完后围栏是否打开
        let fence_after_before = fence_open_after(fence_open, &fence_partial, before);
        // ② 工具名解析 + 工具表护栏
        let parsed = parse_invoke_block(&rest[start..end]);
        let name_known = parsed
            .as_ref()
            .map(|(n, _)| known_tool_names.contains(n))
            .unwrap_or(false);

        if invoke_looks_like_real_leak(stripped_before) && !fence_after_before && name_known {
            // 真泄漏：保留剥过 stray token 的前文（推进围栏），再产出结构化 tool_use。
            if !stripped_before.is_empty() {
                advance_code_fence_state(&mut fence_open, &mut fence_partial, stripped_before);
                pending_text.push_str(stripped_before);
            }
            push_text(&mut blocks, &mut pending_text);
            let (name, input_json) = parsed.expect("parsed is Some when name_known");
            let input: serde_json::Value =
                serde_json::from_str(&input_json).unwrap_or_else(|_| serde_json::json!({}));
            // 统一还原（名字 + 入参）并统一拼块，与结构化 / websearch 路径同口径。
            let tool_use_id = format!("toolu_{}", Uuid::new_v4().to_string().replace('-', ""));
            let completed = CompletedToolUse::from_kiro(tool_use_id, &name, input, tool_name_map);
            blocks.push(completed.to_anthropic_block());
        } else {
            // 不捞（句中 / 围栏内 / 工具名未知 / 解析失败）→ 整块（含 before）当文本，推进围栏。
            let chunk = &rest[..end];
            advance_code_fence_state(&mut fence_open, &mut fence_partial, chunk);
            pending_text.push_str(chunk);
        }
        rest = &rest[end..];
    }

    push_text(&mut blocks, &mut pending_text);
    blocks
}

/// 累积完成的工具调用（`ToolUseEvent` 的所有分片拼接、解析成功后的结果）。
#[derive(Debug, Clone)]
pub struct CompletedToolUse {
    pub id: String,
    pub name: String,
    pub input: serde_json::Value,
}

impl CompletedToolUse {
    /// 从 Kiro 侧 (name, input) 还原为客户端可见的完整工具调用。
    ///
    /// 这是**唯一的还原入口**：名字按 `tool_name_map` 还原、入参按 Kiro 名反向重写
    /// （见 `converter::restore_tool_use_for_client`）。结构化事件、`<invoke>` 文本捞回、
    /// websearch 三条来源都经此收敛，避免各站点各自调用还原逻辑。
    pub fn from_kiro(
        id: String,
        kiro_name: &str,
        input: serde_json::Value,
        tool_name_map: &HashMap<String, String>,
    ) -> Self {
        let (name, input) =
            super::converter::restore_tool_use_for_client(kiro_name, input, tool_name_map);
        Self { id, name, input }
    }

    /// 产出非流式 Anthropic `tool_use` 内容块。**唯一的非流式块拼装点。**
    pub fn to_anthropic_block(&self) -> serde_json::Value {
        json!({
            "type": "tool_use",
            "id": self.id,
            "name": self.name,
            "input": self.input,
        })
    }
}

/// 工具调用 JSON 累积过程中的错误。
///
/// - `InvalidJson`：上游把某个 tool_use 的完整 `input` 拼出来后，仍不是合法 JSON。
/// - `IncompleteJson`：整条流结束时仍有 tool_use 从未收到 `stop=true`，即上游在
///   工具参数写到一半时截断（“流式半截 JSON”）。
///
/// 两种情况都**不能**把半截 / 非法 JSON 当成完整工具调用转发给客户端——那会让
/// 客户端拿到无法解析或语义错误的参数去执行工具。这里显式暴露为错误，由上层
/// 决定回 502（非流式 / 缓冲流）或在 SSE 里补一个 `error` 事件（实时流）。
#[derive(Debug, Clone)]
pub enum ToolJsonAccumulatorError {
    InvalidJson {
        tool_use_id: String,
        name: String,
        message: String,
    },
    IncompleteJson {
        tool_use_id: String,
        name: String,
        bytes: usize,
    },
}

impl ToolJsonAccumulatorError {
    /// Anthropic error 事件里统一的 error.type。
    pub fn error_type(&self) -> &'static str {
        "upstream_tool_json_error"
    }

    pub fn message(&self) -> String {
        match self {
            Self::InvalidJson {
                tool_use_id,
                name,
                message,
            } => format!(
                "Upstream returned invalid JSON for tool_use {} ({}): {}",
                tool_use_id, name, message
            ),
            Self::IncompleteJson {
                tool_use_id,
                name,
                bytes,
            } => format!(
                "Upstream ended before completing tool_use {} ({}) JSON input; received {} bytes. Discard any streamed arguments; the tool call must not be executed.",
                tool_use_id, name, bytes
            ),
        }
    }
}

impl std::fmt::Display for ToolJsonAccumulatorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message())
    }
}

impl std::error::Error for ToolJsonAccumulatorError {}

/// 工具调用参数（JSON）累积器。
///
/// Kiro 把 tool_use 的 `input` JSON 拆成多个 `toolUseEvent` 分片下发，最后一片
/// 带 `stop=true`。按 `tool_use_id` 累积，`stop` 时整体解析校验。
/// 不需要参数改写的工具由 `StreamContext` 同时把原始分片作为 `input_json_delta`
/// 转发（上游 v0.9.6 同款）；需要改写的旧兼容工具仍在解析成功后一次性发出。
#[derive(Debug, Default)]
pub struct ToolJsonAccumulator {
    /// tool_use_id -> (工具名, 已累积的 JSON 分片)
    buffers: HashMap<String, (String, String)>,
}

impl ToolJsonAccumulator {
    pub fn new() -> Self {
        Self {
            buffers: HashMap::new(),
        }
    }

    /// 累积一个 `toolUseEvent` 分片。
    ///
    /// - 未收到 `stop` 时返回 `Ok(None)`，由调用方决定是否同时转发原始分片。
    /// - 收到 `stop` 时把累积的 JSON 整体解析：成功返回 `Ok(Some(CompletedToolUse))`，
    ///   失败返回 `Err(InvalidJson)`。空参数按 `{}` 处理。
    /// - 工具名按 `tool_name_map` 还原为客户端原始名（短名 → 原名）。
    pub fn push(
        &mut self,
        tool_use: &crate::kiro::model::events::ToolUseEvent,
        tool_name_map: &HashMap<String, String>,
    ) -> Result<Option<CompletedToolUse>, ToolJsonAccumulatorError> {
        let entry = self
            .buffers
            .entry(tool_use.tool_use_id.clone())
            .or_insert_with(|| (tool_use.name.clone(), String::new()));
        if entry.0.is_empty() {
            entry.0 = tool_use.name.clone();
        }
        entry.1.push_str(&tool_use.input);

        if !tool_use.stop {
            return Ok(None);
        }

        let (kiro_name, input_json) = self
            .buffers
            .remove(&tool_use.tool_use_id)
            .unwrap_or_else(|| (tool_use.name.clone(), tool_use.input.clone()));
        let input = if input_json.trim().is_empty() {
            serde_json::json!({})
        } else {
            serde_json::from_str::<serde_json::Value>(&input_json).map_err(|e| {
                ToolJsonAccumulatorError::InvalidJson {
                    tool_use_id: tool_use.tool_use_id.clone(),
                    name: kiro_name.clone(),
                    message: e.to_string(),
                }
            })?
        };

        // 通过统一入口还原客户端工具名 + 入参。
        Ok(Some(CompletedToolUse::from_kiro(
            tool_use.tool_use_id.clone(),
            &kiro_name,
            input,
            tool_name_map,
        )))
    }

    /// 流结束时收尾：若仍有从未收到 `stop=true` 的缓冲，说明上游在工具参数
    /// 写到一半时截断，返回 `IncompleteJson`（取字节数最多的那个作代表）。
    pub fn finish(&mut self) -> Result<(), ToolJsonAccumulatorError> {
        if let Some((tool_use_id, (name, input))) = self
            .buffers
            .iter()
            .max_by_key(|(_, (_, input))| input.len())
            .map(|(id, (name, input))| (id.clone(), (name.clone(), input.clone())))
        {
            self.buffers.remove(&tool_use_id);
            return Err(ToolJsonAccumulatorError::IncompleteJson {
                tool_use_id,
                name,
                bytes: input.len(),
            });
        }
        Ok(())
    }
}

/// SSE 事件
#[derive(Debug, Clone)]
pub struct SseEvent {
    pub event: String,
    pub data: serde_json::Value,
}

impl SseEvent {
    pub fn new(event: impl Into<String>, data: serde_json::Value) -> Self {
        Self {
            event: event.into(),
            data,
        }
    }

    /// 格式化为 SSE 字符串
    pub fn to_sse_string(&self) -> String {
        format!(
            "event: {}\ndata: {}\n\n",
            self.event,
            serde_json::to_string(&self.data).unwrap_or_default()
        )
    }
}

/// 内容块状态
#[derive(Debug, Clone)]
struct BlockState {
    block_type: String,
    started: bool,
    stopped: bool,
}

impl BlockState {
    fn new(block_type: impl Into<String>) -> Self {
        Self {
            block_type: block_type.into(),
            started: false,
            stopped: false,
        }
    }
}

/// SSE 状态管理器
///
/// 确保 SSE 事件序列符合 Claude API 规范：
/// 1. message_start 只能出现一次
/// 2. content_block 必须先 start 再 delta 再 stop
/// 3. message_delta 只能出现一次，且在所有 content_block_stop 之后
/// 4. message_stop 在最后
#[derive(Debug)]
pub struct SseStateManager {
    /// message_start 是否已发送
    message_started: bool,
    /// message_delta 是否已发送
    message_delta_sent: bool,
    /// 活跃的内容块状态
    active_blocks: HashMap<i32, BlockState>,
    /// 消息是否已结束
    message_ended: bool,
    /// 下一个块索引
    next_block_index: i32,
    /// 当前 stop_reason
    stop_reason: Option<String>,
    /// 是否有工具调用
    has_tool_use: bool,
    /// 上游拒答的标准化 `stop_details`，仅在 `stop_reason == "refusal"` 时随 `message_delta` 发送
    refusal_stop_details: Option<serde_json::Value>,
}

impl Default for SseStateManager {
    fn default() -> Self {
        Self::new()
    }
}

impl SseStateManager {
    pub fn new() -> Self {
        Self {
            message_started: false,
            message_delta_sent: false,
            active_blocks: HashMap::new(),
            message_ended: false,
            next_block_index: 0,
            stop_reason: None,
            has_tool_use: false,
            refusal_stop_details: None,
        }
    }

    /// 判断指定块是否处于可接收 delta 的打开状态
    fn is_block_open_of_type(&self, index: i32, expected_type: &str) -> bool {
        self.active_blocks
            .get(&index)
            .is_some_and(|b| b.started && !b.stopped && b.block_type == expected_type)
    }

    /// 获取下一个块索引
    pub fn next_block_index(&mut self) -> i32 {
        let index = self.next_block_index;
        self.next_block_index += 1;
        index
    }

    /// 记录工具调用
    pub fn set_has_tool_use(&mut self, has: bool) {
        self.has_tool_use = has;
    }

    /// 设置 stop_reason。`refusal` 是终态：拒答之后同一条流里再到的
    /// contextUsage / exception / 工具 JSON 错误不得把它覆盖成 `max_tokens` 之类的可重试原因。
    pub fn set_stop_reason(&mut self, reason: impl Into<String>) {
        if self.is_refused() {
            return;
        }
        self.stop_reason = Some(reason.into());
    }

    /// 上游是否已因内容策略拒答。
    pub fn is_refused(&self) -> bool {
        self.stop_reason.as_deref() == Some(REFUSAL_STOP_REASON)
    }

    /// 记录上游拒答的标准化 `stop_details`。
    pub fn set_refusal_stop_details(&mut self, details: Option<serde_json::Value>) {
        self.refusal_stop_details = details;
    }

    /// 拒答时的 `stop_details`；未拒答或上游没给任何细节时为 `None`。
    pub fn refusal_stop_details(&self) -> Option<&serde_json::Value> {
        if self.is_refused() {
            self.refusal_stop_details.as_ref()
        } else {
            None
        }
    }

    /// 检查是否存在非 thinking 类型的内容块（如 text 或 tool_use）
    fn has_non_thinking_blocks(&self) -> bool {
        self.active_blocks
            .values()
            .any(|b| b.block_type != "thinking")
    }

    /// 获取最终的 stop_reason
    pub fn get_stop_reason(&self) -> String {
        if let Some(ref reason) = self.stop_reason {
            reason.clone()
        } else if self.has_tool_use {
            "tool_use".to_string()
        } else {
            "end_turn".to_string()
        }
    }

    /// 处理 message_start 事件
    pub fn handle_message_start(&mut self, event: serde_json::Value) -> Option<SseEvent> {
        if self.message_started {
            tracing::debug!("跳过重复的 message_start 事件");
            return None;
        }
        self.message_started = true;
        Some(SseEvent::new("message_start", event))
    }

    /// 处理 content_block_start 事件
    pub fn handle_content_block_start(
        &mut self,
        index: i32,
        block_type: &str,
        data: serde_json::Value,
    ) -> Vec<SseEvent> {
        let mut events = Vec::new();

        // 如果是 tool_use 块，先关闭之前的文本块
        if block_type == "tool_use" {
            self.has_tool_use = true;
            for (block_index, block) in self.active_blocks.iter_mut() {
                if block.block_type == "text" && block.started && !block.stopped {
                    // 自动发送 content_block_stop 关闭文本块
                    events.push(SseEvent::new(
                        "content_block_stop",
                        json!({
                            "type": "content_block_stop",
                            "index": block_index
                        }),
                    ));
                    block.stopped = true;
                }
            }
        }

        // 检查块是否已存在
        if let Some(block) = self.active_blocks.get_mut(&index) {
            if block.started {
                tracing::debug!("块 {} 已启动，跳过重复的 content_block_start", index);
                return events;
            }
            block.started = true;
        } else {
            let mut block = BlockState::new(block_type);
            block.started = true;
            self.active_blocks.insert(index, block);
        }

        events.push(SseEvent::new("content_block_start", data));
        events
    }

    /// 处理 content_block_delta 事件
    pub fn handle_content_block_delta(
        &mut self,
        index: i32,
        data: serde_json::Value,
    ) -> Option<SseEvent> {
        // 确保块已启动
        if let Some(block) = self.active_blocks.get(&index) {
            if !block.started || block.stopped {
                tracing::warn!(
                    "块 {} 状态异常: started={}, stopped={}",
                    index,
                    block.started,
                    block.stopped
                );
                return None;
            }
        } else {
            // 块不存在，可能需要先创建
            tracing::warn!("收到未知块 {} 的 delta 事件", index);
            return None;
        }

        Some(SseEvent::new("content_block_delta", data))
    }

    /// 处理 content_block_stop 事件
    pub fn handle_content_block_stop(&mut self, index: i32) -> Option<SseEvent> {
        if let Some(block) = self.active_blocks.get_mut(&index) {
            if block.stopped {
                tracing::debug!("块 {} 已停止，跳过重复的 content_block_stop", index);
                return None;
            }
            block.stopped = true;
            return Some(SseEvent::new(
                "content_block_stop",
                json!({
                    "type": "content_block_stop",
                    "index": index
                }),
            ));
        }
        None
    }

    /// 异常终止：关闭非 tool_use 的打开块，然后发 Anthropic `error` 事件，
    /// 不发 `message_delta` / `message_stop`。
    ///
    /// 打开中的 tool_use 块故意不发 `content_block_stop`：参数已逐片转发，
    /// 关闭它会让客户端把半截参数当成完整调用去执行。
    pub fn generate_error_events(&mut self, error_type: &str, message: &str) -> Vec<SseEvent> {
        let mut events = Vec::new();
        let mut open: Vec<i32> = self
            .active_blocks
            .iter()
            .filter(|(_, b)| b.started && !b.stopped && b.block_type != "tool_use")
            .map(|(index, _)| *index)
            .collect();
        open.sort_unstable();
        for index in open {
            if let Some(stop) = self.handle_content_block_stop(index) {
                events.push(stop);
            }
        }
        self.message_delta_sent = true;
        self.message_ended = true;
        events.push(SseEvent::new(
            "error",
            json!({
                "type": "error",
                "error": { "type": error_type, "message": message }
            }),
        ));
        events
    }

    /// 是否存在已经开始、尚未结束的 tool_use 块（即参数已部分转发给客户端）。
    fn has_open_tool_use_block(&self) -> bool {
        self.active_blocks
            .values()
            .any(|b| b.started && !b.stopped && b.block_type == "tool_use")
    }

    /// 生成最终事件序列
    pub fn generate_final_events(
        &mut self,
        input_tokens: i32,
        output_tokens: i32,
        cache_creation_input_tokens: i32,
        cache_read_input_tokens: i32,
        cache_creation_5m_input_tokens: i32,
        cache_creation_1h_input_tokens: i32,
    ) -> Vec<SseEvent> {
        let mut events = Vec::new();

        // 关闭所有未关闭的块
        for (index, block) in self.active_blocks.iter_mut() {
            if block.started && !block.stopped {
                events.push(SseEvent::new(
                    "content_block_stop",
                    json!({
                        "type": "content_block_stop",
                        "index": index
                    }),
                ));
                block.stopped = true;
            }
        }

        // 发送 message_delta
        if !self.message_delta_sent {
            self.message_delta_sent = true;
            let mut delta = json!({
                "stop_reason": self.get_stop_reason(),
                "stop_sequence": null
            });
            // 官方约定：拒答时 `stop_details` 放在 `message_delta.delta` 里。
            if let Some(details) = self.refusal_stop_details() {
                delta["stop_details"] = details.clone();
            }
            events.push(SseEvent::new(
                "message_delta",
                json!({
                    "type": "message_delta",
                    "delta": delta,
                    "usage": {
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "cache_creation_input_tokens": cache_creation_input_tokens,
                        "cache_read_input_tokens": cache_read_input_tokens,
                        "cache_creation": {
                            "ephemeral_5m_input_tokens": cache_creation_5m_input_tokens,
                            "ephemeral_1h_input_tokens": cache_creation_1h_input_tokens
                        }
                    }
                }),
            ));
        }

        // 发送 message_stop
        if !self.message_ended {
            self.message_ended = true;
            events.push(SseEvent::new(
                "message_stop",
                json!({ "type": "message_stop" }),
            ));
        }

        events
    }
}


/// 上游成功结束却没有返回任何 assistant 内容时给客户端的稳定错误信息。
///
/// 这是协议错误而不是一条模型回复：不能伪造文本，也不能继续发送正常的
/// `message_stop`，否则 Claude Code 会把空结果标记为 success。
pub(crate) const UPSTREAM_EMPTY_COMPLETION_MESSAGE: &str =
    "Upstream completed without producing any response content.";

/// 拒答打断参数已部分转发的工具调用时给客户端的错误信息。
pub(crate) const TOOL_STREAM_REFUSAL_MESSAGE: &str =
    "Upstream refusal interrupted an incomplete tool call; discard its streamed arguments.";

/// `metadataEvent` 未携带具体解释时使用的可见拒绝文案。
pub(crate) const UPSTREAM_REFUSAL_MESSAGE: &str =
    "The upstream model refused to continue this conversation.";

/// 一次上游拒答的对外表达：可见说明 + Anthropic 官方格式的 `stop_details`。
///
/// 流式上下文自己维护等价状态；非流式路径与 web_search 循环共用这个结构。
#[derive(Debug, Clone)]
pub(crate) struct UpstreamRefusal {
    /// 可见说明；上游没给 explanation 时用 [`UPSTREAM_REFUSAL_MESSAGE`]。
    pub explanation: String,
    /// 上游没给任何细节时为 `None`。
    pub stop_details: Option<serde_json::Value>,
}

impl UpstreamRefusal {
    pub(crate) fn from_metadata(metadata: &crate::kiro::model::events::MetadataEvent) -> Self {
        Self {
            explanation: metadata
                .refusal_explanation()
                .unwrap_or(UPSTREAM_REFUSAL_MESSAGE)
                .to_string(),
            stop_details: metadata.anthropic_stop_details(),
        }
    }
}

/// 流处理上下文
pub struct StreamContext {
    /// SSE 状态管理器
    pub state_manager: SseStateManager,
    /// 请求的模型名称
    pub model: String,
    /// 消息 ID
    pub message_id: String,
    /// 整个 prompt 的输入 tokens（请求侧本地估算，统一系数口径，含被缓存覆盖的部分）。
    /// contextUsage 不可用时，最终用量回退到它。
    pub input_tokens: i32,
    /// `message_start` 上报的 prompt 总量（按模型系数的本地估算）。
    /// 只影响 `message_start`，不参与最终用量。默认与 `input_tokens` 相同。
    pub message_start_input_tokens: i32,
    /// Kiro 上下文占用百分比，是最终输入计费的首要依据。
    pub context_usage_percentage: Option<f64>,
    /// 输出 tokens 累计
    pub output_tokens: i32,
    /// 用整段内容重算 token，避免结果受上游 chunk 切分影响。
    output_text: String,
    output_thinking: String,
    output_aux_tokens: i32,
    /// 上游实际返回的思考形式（native / redacted / tag / suppressed），按优先级取最高
    returned_thinking_mode: Option<&'static str>,
    /// 上游实际返回的思考字符数
    returned_thinking_chars: u64,
    /// 工具块索引映射 (tool_id -> block_index)
    pub tool_block_indices: HashMap<String, i32>,
    /// 逐片转发中的工具参数（block_index -> 已发出的原始 JSON），用于按累计内容估算
    /// 输出 token，避免分片越多估得越高。
    tool_input_streamed: HashMap<i32, String>,
    /// 工具名称反向映射（短名称 → 原始名称），用于响应时还原
    pub tool_name_map: HashMap<String, String>,
    /// 本次请求声明的所有工具名（原始 client 名）。`<invoke>` 文本容错的灾难兜底：
    /// 只有合成名在此集合里才允许捞回成结构化 tool_use，否则当文本吐出。
    /// 为空（请求未带 tools）时不捞回任何 invoke——宁可漏捞，不可误执行。
    pub known_tool_names: std::collections::HashSet<String>,
    /// 跨整条流的「代码围栏」奇偶状态：每遇到一行以 ``` 开头就翻转。
    /// 在围栏内（true）时，`<invoke>` 一律不捞回（视为正文展示的代码块）。
    pub code_fence_open: bool,
    /// 围栏检测的「未完成行」累加器：只在遇到换行时才对完整行判定是否为 ``` 围栏行。
    /// 这样即使 ``` 分隔符被切分到多个 chunk（如 `` `` + ` ``），重组成完整行后仍能正确识别。
    pub fence_scan_partial: String,
    /// thinking 是否启用
    pub thinking_enabled: bool,
    /// thinking 内容缓冲区
    pub thinking_buffer: String,
    /// invoke 文本嗅探缓冲区（用于从明文流里嗅探字面 `<invoke>` 工具调用块）
    pub invoke_sniff_buffer: String,
    /// 是否在 thinking 块内
    pub in_thinking_block: bool,
    /// thinking 块是否已提取完成
    pub thinking_extracted: bool,
    /// thinking 块索引
    pub thinking_block_index: Option<i32>,
    /// 上游原生 reasoningContentEvent 下发的 thinking 签名
    pending_thinking_signature: Option<String>,
    /// 文本块索引（thinking 启用时动态分配）
    pub text_block_index: Option<i32>,
    /// 是否需要剥离 thinking 内容开头的换行符
    /// 模型输出 `<thinking>\n` 时，`\n` 可能与标签在同一 chunk 或下一 chunk
    strip_thinking_leading_newline: bool,
    /// 中转层 CacheMeter 的缓存覆盖情况（estimate 口径）。最终上报时按真实 total
    /// 做互斥分摊：`input + cache_creation + cache_read == total`，避免把被缓存
    /// 覆盖的前缀重复计进 input_tokens。
    pub cache_usage: super::cache_metering::CacheUsage,
    pub cache_meter: Option<super::cache_metering::SharedCacheMeter>,
    /// meteringEvent 上报的 credit 计费量（上游真实下发）
    pub credits: f64,
    /// 复读熔断：最近一次作为输出吐出的「尾行」内容（去空白）。
    /// 模型长上下文退化时可能把同一个短 token 一行一行无限复读，
    /// 我们在内容入口处统计「同一短行连续重复了多少次」。
    repeat_guard_last_line: String,
    /// 复读熔断：当前尾行已连续重复的次数。
    repeat_guard_run: u32,
    /// 复读熔断：是否已经触发过熔断（触发后本轮后续文本一律丢弃，不再吐、不写历史）。
    repeat_guard_tripped: bool,
    /// 工具调用参数 JSON 累积器：按 tool_use_id 缓冲分片，`stop` 时整体解析，
    /// 避免把“流式半截 JSON”当成完整工具调用转发。
    tool_json_accumulator: ToolJsonAccumulator,
    /// 工具调用 JSON 错误（非法 / 半截）。一旦置位，收尾时补发 `error` 事件，
    /// 上层据此把本次请求记为 error 而非 success。
    tool_json_error: Option<ToolJsonAccumulatorError>,
    /// 拒答打断了一个参数已部分转发的工具调用。收尾以 `permission_error` 结束。
    tool_stream_refused: bool,
    /// 跨 chunk 过滤混入 assistant 文本的字面 `<tool_use>` XML 泄漏。
    tool_use_xml_filter: ToolUseXmlLeakFilter,
    /// 正常 EOF 时是否检测到了“成功但无任何输出”的上游协议错误。
    empty_completion_error: bool,
    /// 上游拒答时的可见说明。推迟到收尾、且只在本轮没有其它正文时写入，
    /// 避免把拒答文案接在半截回答后面。
    refusal_explanation: Option<String>,
}

impl StreamContext {
    /// 解析最终上报口径的 `(input_tokens, cache_creation, cache_read)`。
    ///
    /// public total 优先使用 Kiro contextUsage 直接换算，缺失时回退请求计数；
    /// 再由 cache profile 做互斥分摊。
    pub fn resolved_usage(&self) -> (i32, i32, i32) {
        let usage = self.resolved_cache_usage();
        (usage.input, usage.creation, usage.read)
    }

    pub fn resolved_cache_usage(&self) -> super::cache_metering::ResolvedCacheUsage {
        let total_real = crate::token::finalize_public_input_tokens(
            self.input_tokens,
            self.context_usage_percentage,
            &self.model,
            self.output_tokens,
        );
        self.cache_usage.resolve_against_total(total_real)
    }

    fn refresh_output_tokens(&mut self) {
        self.output_tokens = estimate_tokens(&self.output_text)
            + estimate_tokens(&self.output_thinking)
            + self.output_aux_tokens;
        if self.output_tokens <= 0 {
            self.output_tokens = 1;
        }
    }

    /// 工具调用 JSON 错误信息（非法 / 半截）。上层据此把本次请求记为 error、
    /// 或在非流式路径返回 502。无错误时返回 `None`。
    pub fn tool_json_error_message(&self) -> Option<String> {
        self.tool_json_error.as_ref().map(|err| err.message())
    }

    /// 拒答打断了参数已部分转发的工具调用时的错误信息；上层据此记 error。
    pub fn tool_stream_refusal_message(&self) -> Option<&'static str> {
        self.tool_stream_refused.then_some(TOOL_STREAM_REFUSAL_MESSAGE)
    }

    /// 异常终止：先按 thinking 规则关闭 thinking 块（补 signature），再由状态机
    /// 关闭其它非工具块并发出 `error`。
    pub fn generate_error_events(&mut self, error_type: &str, message: &str) -> Vec<SseEvent> {
        let mut events = self.close_open_thinking_block();
        events.extend(self.state_manager.generate_error_events(error_type, message));
        events
    }

    pub fn commit_cache(&self) {
        if let Some(cache) = &self.cache_meter {
            self.cache_usage.commit(cache);
        }
    }

    /// 创建 StreamContext
    pub fn new_with_thinking(
        model: impl Into<String>,
        input_tokens: i32,
        thinking_enabled: bool,
        tool_name_map: HashMap<String, String>,
        known_tool_names: std::collections::HashSet<String>,
    ) -> Self {
        Self {
            state_manager: SseStateManager::new(),
            model: model.into(),
            message_id: format!("msg_{}", Uuid::new_v4().to_string().replace('-', "")),
            input_tokens,
            message_start_input_tokens: input_tokens,
            context_usage_percentage: None,
            output_tokens: 0,
            output_text: String::new(),
            output_thinking: String::new(),
            output_aux_tokens: 0,
            returned_thinking_mode: None,
            returned_thinking_chars: 0,
            tool_block_indices: HashMap::new(),
            tool_input_streamed: HashMap::new(),
            tool_name_map,
            known_tool_names,
            code_fence_open: false,
            fence_scan_partial: String::new(),
            thinking_enabled,
            thinking_buffer: String::new(),
            invoke_sniff_buffer: String::new(),
            in_thinking_block: false,
            thinking_extracted: false,
            thinking_block_index: None,
            pending_thinking_signature: None,
            text_block_index: None,
            strip_thinking_leading_newline: false,
            cache_usage: super::cache_metering::CacheUsage::default(),
            cache_meter: None,
            credits: 0.0,
            repeat_guard_last_line: String::new(),
            repeat_guard_run: 0,
            repeat_guard_tripped: false,
            tool_json_accumulator: ToolJsonAccumulator::new(),
            tool_json_error: None,
            tool_stream_refused: false,
            refusal_explanation: None,
            tool_use_xml_filter: ToolUseXmlLeakFilter::default(),
            empty_completion_error: false,
        }
    }

    /// 是否已经把本轮判定为上游空响应。
    pub fn has_empty_completion_error(&self) -> bool {
        self.empty_completion_error
    }

    /// 是否存在可以交付给 Anthropic 客户端的实际内容。
    ///
    /// 初始空 text block、usage/context 事件和 message_start 都不算输出；文本、
    /// thinking、redacted thinking、tool_use 任一存在即可视为有效完成。
    fn has_meaningful_output(&self) -> bool {
        !self.output_text.trim().is_empty()
            || !self.output_thinking.trim().is_empty()
            || self.output_aux_tokens > 0
    }

    /// 生成 message_start 事件
    ///
    /// 此时上游的 contextUsage 还没到，总量只能用请求侧的本地估算（按模型系数）；
    /// 缓存拆分与收尾的 `message_delta.usage` 走同一个 `resolve_against_total`，
    /// 所以两处的 input / cache_creation / cache_read 占比一致，差别只剩总量的
    /// 估算误差。
    ///
    /// 上游没有下发 contextUsage 时，收尾回退到统一系数的估算值。两个估算口径
    /// 相同的模型（未标定系数的模型）两处数字完全相同，其余模型相差一个系数比。
    pub fn create_message_start_event(&self) -> serde_json::Value {
        let usage = self
            .cache_usage
            .resolve_against_total(self.message_start_input_tokens);
        json!({
            "type": "message_start",
            "message": {
                "id": self.message_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": self.model,
                "stop_reason": null,
                "stop_sequence": null,
                "usage": {
                    "input_tokens": usage.input,
                    "output_tokens": 1,
                    "cache_creation_input_tokens": usage.creation,
                    "cache_read_input_tokens": usage.read,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": usage.creation_5m,
                        "ephemeral_1h_input_tokens": usage.creation_1h
                    }
                }
            }
        })
    }

    /// 生成初始事件序列 (message_start + 文本块 start)
    ///
    /// 当 thinking 启用时，不在初始化时创建文本块，而是等到实际收到内容时再创建。
    /// 这样可以确保 thinking 块（索引 0）在文本块（索引 1）之前。
    pub fn generate_initial_events(&mut self) -> Vec<SseEvent> {
        let mut events = Vec::new();

        // message_start
        let msg_start = self.create_message_start_event();
        if let Some(event) = self.state_manager.handle_message_start(msg_start) {
            events.push(event);
        }

        // 如果启用了 thinking，不在这里创建文本块
        // thinking 块和文本块会在 process_content_with_thinking 中按正确顺序创建
        if self.thinking_enabled {
            return events;
        }

        // 创建初始文本块（仅在未启用 thinking 时）
        let text_block_index = self.state_manager.next_block_index();
        self.text_block_index = Some(text_block_index);
        let text_block_events = self.state_manager.handle_content_block_start(
            text_block_index,
            "text",
            json!({
                "type": "content_block_start",
                "index": text_block_index,
                "content_block": {
                    "type": "text",
                    "text": ""
                }
            }),
        );
        events.extend(text_block_events);

        events
    }

    /// 处理 Kiro 事件并转换为 Anthropic SSE 事件
    pub fn process_kiro_event(&mut self, event: &Event) -> Vec<SseEvent> {
        match event {
            Event::AssistantResponse(resp) => self.process_assistant_response(&resp.content),
            Event::ToolUse(tool_use) => self.process_tool_use(tool_use),
            Event::ReasoningContent(reasoning) => self.process_reasoning_content(reasoning),
            Event::Metadata(metadata) => {
                if !metadata.is_content_filtered() {
                    tracing::debug!(
                        stop_reason = ?metadata.stop_reason,
                        "收到 Kiro metadataEvent"
                    );
                    if let Some(reason) = metadata.native_truncation_stop_reason() {
                        self.state_manager.set_stop_reason(reason);
                    }
                    return Vec::new();
                }

                tracing::warn!("上游模型因内容策略拒绝响应: {}", metadata.refusal_detail());
                self.state_manager.set_stop_reason(REFUSAL_STOP_REASON);
                self.state_manager
                    .set_refusal_stop_details(metadata.anthropic_stop_details());
                self.refusal_explanation = Some(
                    metadata
                        .refusal_explanation()
                        .unwrap_or(UPSTREAM_REFUSAL_MESSAGE)
                        .to_string(),
                );
                Vec::new()
            }
            Event::ContextUsage(context_usage) => {
                self.context_usage_percentage = Some(context_usage.context_usage_percentage);
                // 上下文使用量达到 100% 时，设置 stop_reason 为 model_context_window_exceeded
                if context_usage.context_usage_percentage >= 100.0 {
                    self.state_manager
                        .set_stop_reason("model_context_window_exceeded");
                }
                tracing::debug!(
                    "收到 contextUsageEvent: {}%",
                    context_usage.context_usage_percentage
                );
                Vec::new()
            }
            Event::Metering(metering) => {
                // 上游 meteringEvent 只下发 credit；token / cache 字段不存在。
                self.credits += metering.usage;
                tracing::debug!("metering credits +{:.6}", metering.usage);
                Vec::new()
            }
            Event::Error {
                error_code,
                error_message,
            } => {
                tracing::error!("收到错误事件: {} - {}", error_code, error_message);
                Vec::new()
            }
            Event::Exception {
                exception_type,
                message,
            } => {
                // 处理 ContentLengthExceededException
                if exception_type == "ContentLengthExceededException" {
                    self.state_manager.set_stop_reason("max_tokens");
                }
                tracing::warn!("收到异常事件: {} - {}", exception_type, message);
                Vec::new()
            }
            Event::Unknown {
                event_type,
                payload,
            } => {
                // trace 级别保留 payload 仅用于协议升级诊断；默认生产日志不会输出。
                tracing::trace!(
                    event_type = %event_type,
                    payload = %String::from_utf8_lossy(payload),
                    "收到未知 Kiro 事件"
                );
                Vec::new()
            }
        }
    }

    /// 处理助手响应事件
    fn process_assistant_response(&mut self, content: &str) -> Vec<SseEvent> {
        // 先过滤字面 <tool_use> XML 泄漏（跨 chunk）。过滤后为空可能是过滤器在缓冲
        // 半个标签，直接返回；后续 token 估算与文本处理都用过滤后内容
        // （被剥离的 XML 因此不计入 output_tokens）。
        let content = self.tool_use_xml_filter.filter(content);
        if content.is_empty() {
            return Vec::new();
        }

        let content = content.as_str();

        let mut events = Vec::new();
        if self.is_thinking_block_open() && !self.in_thinking_block {
            events.extend(self.close_open_thinking_block());
        }

        self.output_text.push_str(content);
        self.refresh_output_tokens();

        // 如果启用了thinking，需要处理thinking块
        if self.thinking_enabled {
            events.extend(self.process_content_with_thinking(content));
            return events;
        }

        // 非 thinking 模式同样复用统一的 text_delta 发送逻辑，
        // 以便在 tool_use 自动关闭文本块后能够自愈重建新的文本块，避免“吞字”。
        events.extend(self.create_text_delta_events(content));
        events
    }

    /// 处理包含thinking块的内容
    fn process_content_with_thinking(&mut self, content: &str) -> Vec<SseEvent> {
        let mut events = Vec::new();

        // 将内容添加到缓冲区进行处理
        self.thinking_buffer.push_str(content);

        loop {
            if !self.in_thinking_block && !self.thinking_extracted {
                // 查找 <thinking> 开始标签（跳过被反引号包裹的）
                if let Some(start_pos) = find_real_thinking_start_tag(&self.thinking_buffer) {
                    // 发送 <thinking> 之前的内容作为 text_delta
                    // 注意：如果前面只是空白字符（如 adaptive 模式返回的 \n\n），则跳过，
                    // 避免在 thinking 块之前产生无意义的 text 块导致客户端解析失败
                    let before_thinking = self.thinking_buffer[..start_pos].to_string();
                    if !before_thinking.is_empty() && !before_thinking.trim().is_empty() {
                        events.extend(self.create_text_delta_events(&before_thinking));
                    }

                    // 进入 thinking 块
                    self.in_thinking_block = true;
                    self.strip_thinking_leading_newline = true;
                    self.thinking_buffer =
                        self.thinking_buffer[start_pos + "<thinking>".len()..].to_string();

                    // 创建 thinking 块的 content_block_start 事件
                    let thinking_index = self.state_manager.next_block_index();
                    self.thinking_block_index = Some(thinking_index);
                    let start_events = self.state_manager.handle_content_block_start(
                        thinking_index,
                        "thinking",
                        json!({
                            "type": "content_block_start",
                            "index": thinking_index,
                            "content_block": {
                                "type": "thinking",
                                "thinking": ""
                            }
                        }),
                    );
                    events.extend(start_events);
                } else {
                    // 没有找到 <thinking>，检查是否可能是部分标签
                    // 保留可能是部分标签的内容
                    let target_len = self
                        .thinking_buffer
                        .len()
                        .saturating_sub("<thinking>".len());
                    let safe_len = find_char_boundary(&self.thinking_buffer, target_len);
                    if safe_len > 0 {
                        let safe_content = self.thinking_buffer[..safe_len].to_string();
                        // 如果 thinking 尚未提取，且安全内容只是空白字符，
                        // 则不发送为 text_delta，继续保留在缓冲区等待更多内容。
                        // 这避免了 4.6 模型中 <thinking> 标签跨事件分割时，
                        // 前导空白（如 "\n\n"）被错误地创建为 text 块，
                        // 导致 text 块先于 thinking 块出现的问题。
                        if !safe_content.is_empty() && !safe_content.trim().is_empty() {
                            events.extend(self.create_text_delta_events(&safe_content));
                            self.thinking_buffer = self.thinking_buffer[safe_len..].to_string();
                        }
                    }
                    break;
                }
            } else if self.in_thinking_block {
                // 剥离 <thinking> 标签后紧跟的换行符（可能跨 chunk）
                if self.strip_thinking_leading_newline {
                    if self.thinking_buffer.starts_with('\n') {
                        self.thinking_buffer = self.thinking_buffer[1..].to_string();
                        self.strip_thinking_leading_newline = false;
                    } else if !self.thinking_buffer.is_empty() {
                        // buffer 非空但不以 \n 开头，不再需要剥离
                        self.strip_thinking_leading_newline = false;
                    }
                    // buffer 为空时保留标志，等待下一个 chunk
                }

                // 在 thinking 块内，查找 </thinking> 结束标签（跳过被反引号包裹的）
                if let Some(end_pos) = find_real_thinking_end_tag(&self.thinking_buffer) {
                    // 提取 thinking 内容
                    let thinking_content = self.thinking_buffer[..end_pos].to_string();
                    let thinking_content = self.repeat_guard_filter(&thinking_content);
                    if !thinking_content.is_empty() {
                        if let Some(thinking_index) = self.thinking_block_index {
                            events.push(
                                self.emit_tag_thinking(thinking_index, &thinking_content),
                            );
                        }
                    }

                    // 结束 thinking 块
                    self.in_thinking_block = false;
                    self.thinking_extracted = true;

                    // 发送空的 thinking_delta 事件，然后发送 content_block_stop 事件
                    if let Some(thinking_index) = self.thinking_block_index {
                        // 先发送空的 thinking_delta
                        events.push(self.create_thinking_delta_event(thinking_index, ""));
                        // 再发送 content_block_stop
                        if let Some(stop_event) =
                            self.state_manager.handle_content_block_stop(thinking_index)
                        {
                            events.push(stop_event);
                        }
                    }

                    // 剥离 `</thinking>\n\n`（find_real_thinking_end_tag 已确认 \n\n 存在）
                    self.thinking_buffer =
                        self.thinking_buffer[end_pos + "</thinking>\n\n".len()..].to_string();
                } else {
                    // 没有找到结束标签，发送当前缓冲区内容作为 thinking_delta。
                    // 保留末尾可能是部分 `</thinking>\n\n` 的内容：
                    // find_real_thinking_end_tag 要求标签后有 `\n\n` 才返回 Some，
                    // 因此保留区必须覆盖 `</thinking>\n\n` 的完整长度（13 字节），
                    // 否则当 `</thinking>` 已在 buffer 但 `\n\n` 尚未到达时，
                    // 标签的前几个字符会被错误地作为 thinking_delta 发出。
                    let target_len = self
                        .thinking_buffer
                        .len()
                        .saturating_sub("</thinking>\n\n".len());
                    let safe_len = find_char_boundary(&self.thinking_buffer, target_len);
                    if safe_len > 0 {
                        let safe_content = self.thinking_buffer[..safe_len].to_string();
                        let safe_content = self.repeat_guard_filter(&safe_content);
                        if !safe_content.is_empty() {
                            if let Some(thinking_index) = self.thinking_block_index {
                                events.push(
                                    self.emit_tag_thinking(thinking_index, &safe_content),
                                );
                            }
                        }
                        self.thinking_buffer = self.thinking_buffer[safe_len..].to_string();
                    }
                    break;
                }
            } else {
                // thinking 已提取完成，剩余内容作为 text_delta
                if !self.thinking_buffer.is_empty() {
                    let remaining = self.thinking_buffer.clone();
                    self.thinking_buffer.clear();
                    events.extend(self.create_text_delta_events(&remaining));
                }
                break;
            }
        }

        events
    }

    /// 创建 text_delta 事件（带 invoke 嗅探的统一明文漏斗）
    ///
    /// 这是 thinking / 非 thinking 两条路径 + 两个端点唯一共用的明文出口。
    /// 在这里把文本累进 `invoke_sniff_buffer`，循环嗅探完整的字面 `<invoke>` 工具调用块：
    /// - 命中完整块：先把块前文本（剥掉尾部独立的 `call`/`count` 行）走 `emit_text_delta_raw` 吐出，
    ///   再合成结构化 tool_use 事件，再继续循环；
    /// - 未命中完整块：保留可能的部分标签尾巴留在缓冲区，其余走 `emit_text_delta_raw`。
    fn create_text_delta_events(&mut self, text: &str) -> Vec<SseEvent> {
        if text.is_empty() {
            return Vec::new();
        }
        self.invoke_sniff_buffer.push_str(text);
        self.drain_invoke_sniff_buffer(false)
    }

    /// 行首未闭合 `<invoke` 块的字节上限。仅用于防止"行首一个永不闭合的 `<invoke`
    /// 把整条流永久 hold 住"这种极端情况；正常的 invoke（哪怕是大 patch）都远小于此，
    /// 所以不会误杀合法的多行/分片工具调用。
    const MAX_INVOKE_HOLD_BYTES: usize = 262_144;

    /// 嗅探并排空 `invoke_sniff_buffer`
    ///
    /// - `flush=false`（流式中途）：未命中完整块时，保留可能是部分标签的尾巴（最长一个未闭合
    ///   `<invoke` 块或一段疑似开标签前缀），其余前缀文本走 `emit_text_delta_raw` 吐出。
    /// - `flush=true`（流末尾）：不再保留尾巴，剩余全部走 `emit_text_delta_raw` 吐出（防尾字节丢）。
    fn drain_invoke_sniff_buffer(&mut self, flush: bool) -> Vec<SseEvent> {
        let mut events = Vec::new();
        // Drive the loop on an owned local buffer taken out of `self` ONCE, instead of
        // cloning `self.invoke_sniff_buffer` on every iteration. Under degraded-model
        // floods this buffer can grow up to MAX_INVOKE_HOLD_BYTES, so a per-iteration
        // full clone was O(n) per loop (quadratic overall). The only in-loop allocation
        // now is the (smaller) remainder after a reclaimed block. Every exit path writes
        // the intended remainder back into `self.invoke_sniff_buffer` (empty if fully
        // consumed); the Some->Some path keeps looping on the local `buf`.
        let mut buf = std::mem::take(&mut self.invoke_sniff_buffer);
        loop {
            match find_invoke_start(&buf) {
                Some(start) => {
                    match find_invoke_block_end(&buf, start) {
                        Some(end) => {
                            // 命中完整块：先判定它像真泄漏还是正文讨论（P1 歧义信号）
                            let before = strip_trailing_stray_tokens(&buf[..start]);
                            // 🅱 先把 before 里的围栏开合并进一个「试算」状态：如果这个 <invoke>
                            // 落在代码围栏内（正文展示的代码块），一律不捞回，当文本吐出。
                            let fence_after_before = fence_open_after(
                                self.code_fence_open,
                                &self.fence_scan_partial,
                                before,
                            );
                            // 🅳 灾难兜底：只有解析出的工具名在本次请求声明的工具表里，才允许捞回。
                            // 表为空（请求没带 tools）或名字不在表里 → 当文本吐，宁可漏捞不可误执行。
                            let parsed = parse_invoke_block(&buf[start..end]);
                            let name_known = parsed
                                .as_ref()
                                .map(|(n, _)| self.known_tool_names.contains(n))
                                .unwrap_or(false);
                            if invoke_looks_like_real_leak(before)
                                && !fence_after_before
                                && name_known
                            {
                                // 真泄漏：吐块前文本（剥掉尾部独立的 call/count 行）+ 合成 tool_use
                                if !before.is_empty() {
                                    events.extend(self.emit_text_delta_raw(before));
                                }
                                // parsed 在上面已确认是 Some 且 name_known
                                let (name, input_json) =
                                    parsed.expect("parsed is Some when name_known");
                                // 解析完整入参 → 统一还原 → 统一发出（与结构化 toolUseEvent 同一发出口）。
                                let input: serde_json::Value =
                                    serde_json::from_str(&input_json).unwrap_or_else(|_| json!({}));
                                let tool_use_id = format!(
                                    "toolu_{}",
                                    Uuid::new_v4().to_string().replace('-', "")
                                );
                                let completed = CompletedToolUse::from_kiro(
                                    tool_use_id,
                                    &name,
                                    input,
                                    &self.tool_name_map,
                                );
                                events.extend(self.emit_completed_tool_use(completed));
                            } else {
                                // 不捞回（嵌句中 / 围栏内 / 工具名未知 / 解析失败）→ 整段当普通文本吐出
                                events.extend(self.emit_text_delta_raw(&buf[..end]));
                            }
                            // 推进本地缓冲区到块之后，继续循环（不再回写 self、不再整体 clone）
                            buf = buf[end..].to_string();
                            continue;
                        }
                        None => {
                            // 块还没到齐。先用 P1 行首判定：不在行首的 <invoke 当讨论文本，
                            // 直接整段吐出，不进 hold 缓冲（P2：避免 hold 住后续文本到流末尾）。
                            let before = strip_trailing_stray_tokens(&buf[..start]);
                            // 🅱 围栏内的未闭合 <invoke> 也不 hold（是正文代码块），直接当文本吐。
                            let fence_after_before = fence_open_after(
                                self.code_fence_open,
                                &self.fence_scan_partial,
                                before,
                            );
                            if !invoke_looks_like_real_leak(before) || fence_after_before {
                                if !buf.is_empty() {
                                    events.extend(self.emit_text_delta_raw(&buf));
                                }
                                break;
                            }
                            // 行首的未闭合块：把 start 之前的文本吐出，保留 start.. 等闭合
                            if start > 0 {
                                events.extend(self.emit_text_delta_raw(&buf[..start]));
                            }
                            let remainder = buf[start..].to_string();
                            if flush {
                                // flush 模式：残留半块当普通文本吐出
                                if !remainder.is_empty() {
                                    events.extend(self.emit_text_delta_raw(&remainder));
                                }
                            } else {
                                // P2 上限：hold 的 <invoke 块累计超过阈值仍没等到 </invoke>，
                                // 放弃等待，当普通文本吐出，避免无限期 hold 后续文本。
                                // 仅用纯字节上限兜底"永不闭合的 `<invoke` 把流卡死"；
                                // 不再按换行数放弃——多行参数（apply_patch 等）是常态，
                                // 换行数不是放弃 hold 的好信号，否则会误杀分片到达的合法 invoke。
                                let too_long = remainder.len() > Self::MAX_INVOKE_HOLD_BYTES;
                                if too_long {
                                    events.extend(self.emit_text_delta_raw(&remainder));
                                } else {
                                    // 保留半块到 self，等下一片到达再续
                                    self.invoke_sniff_buffer = remainder;
                                }
                            }
                            break;
                        }
                    }
                }
                None => {
                    // 没有任何 invoke 开标签
                    if flush {
                        if !buf.is_empty() {
                            events.extend(self.emit_text_delta_raw(&buf));
                        }
                    } else {
                        // 保留一段可能是部分 `<invoke` 开标签前缀的尾巴，其余吐出
                        let keep = partial_invoke_tag_suffix_len(&buf);
                        let split = buf.len() - keep;
                        let safe = find_char_boundary(&buf, split);
                        if safe > 0 {
                            events.extend(self.emit_text_delta_raw(&buf[..safe]));
                        }
                        self.invoke_sniff_buffer = buf[safe..].to_string();
                    }
                    break;
                }
            }
        }
        events
    }

    /// 创建 text_delta 事件（原始逻辑，无嗅探）
    ///
    /// 如果文本块尚未创建，会先创建文本块。
    /// 当发生 tool_use 时，状态机会自动关闭当前文本块；后续文本会自动创建新的文本块继续输出。
    ///
    /// 返回值包含可能的 content_block_start 事件和 content_block_delta 事件。
    /// 在普通文本或 thinking 内容出口处执行跨 chunk 的短行复读熔断。
    fn repeat_guard_filter(&mut self, text: &str) -> String {
        // 已跳闸：本轮剩余文本全部丢弃，断雪球。
        if self.repeat_guard_tripped {
            return String::new();
        }

        let mut kept = String::new();
        // 用 split_inclusive 保留换行符，确保放行的正常文本不丢字节。
        for segment in text.split_inclusive('\n') {
            let line = segment.trim();
            if is_repeat_guard_candidate(line) {
                if line == self.repeat_guard_last_line {
                    self.repeat_guard_run += 1;
                } else {
                    self.repeat_guard_last_line = line.to_string();
                    self.repeat_guard_run = 1;
                }
                if self.repeat_guard_run >= REPEAT_GUARD_TRIP_THRESHOLD {
                    tracing::warn!(
                        repeated_line = %line,
                        threshold = REPEAT_GUARD_TRIP_THRESHOLD,
                        "检测到模型短 token 复读，熔断本轮输出"
                    );
                    // 跳闸：丢弃这一行及本轮后续所有文本。已经放行的 kept 保留
                    // （阈值内的少量重复无害），但不再追加，并标记 tripped。
                    self.repeat_guard_tripped = true;
                    return kept;
                }
                // 阈值内：照常放行（少量引导词重复是正常的）。
                kept.push_str(segment);
            } else {
                // 普通文本行（含空行）：重置复读计数，正常放行。
                if !line.is_empty() {
                    self.repeat_guard_last_line = line.to_string();
                    self.repeat_guard_run = 0;
                }
                kept.push_str(segment);
            }
        }
        kept
    }

    fn emit_text_delta_raw(&mut self, text: &str) -> Vec<SseEvent> {
        let mut events = Vec::new();

        // 这里已经位于 invoke 嗅探之后，只处理真正要作为普通文本交付的内容；
        // 工具调用参数不会经过此熔断，避免误改合法参数中的重复短行。
        let kept = self.repeat_guard_filter(text);
        if kept.is_empty() {
            return events;
        }
        let text = kept.as_str();

        // 🅱 维护跨流的代码围栏奇偶状态：所有真正作为「文本」吐出的内容都过这里，
        // 在此累进围栏状态，使后续 <invoke> 能判断自己是否落在代码块内。
        let mut fence_open = self.code_fence_open;
        let mut fence_partial = std::mem::take(&mut self.fence_scan_partial);
        advance_code_fence_state(&mut fence_open, &mut fence_partial, text);
        self.code_fence_open = fence_open;
        self.fence_scan_partial = fence_partial;

        // 如果当前 text_block_index 指向的块已经被关闭（例如 tool_use 开始时自动 stop），
        // 则丢弃该索引并创建新的文本块继续输出，避免 delta 被状态机拒绝导致“吞字”。
        if let Some(idx) = self.text_block_index {
            if !self.state_manager.is_block_open_of_type(idx, "text") {
                self.text_block_index = None;
            }
        }

        // 获取或创建文本块索引
        let text_index = if let Some(idx) = self.text_block_index {
            idx
        } else {
            // 文本块尚未创建，需要先创建
            let idx = self.state_manager.next_block_index();
            self.text_block_index = Some(idx);

            // 发送 content_block_start 事件
            let start_events = self.state_manager.handle_content_block_start(
                idx,
                "text",
                json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "text",
                        "text": ""
                    }
                }),
            );
            events.extend(start_events);
            idx
        };

        // 发送 content_block_delta 事件
        if let Some(delta_event) = self.state_manager.handle_content_block_delta(
            text_index,
            json!({
                "type": "content_block_delta",
                "index": text_index,
                "delta": {
                    "type": "text_delta",
                    "text": text
                }
            }),
        ) {
            events.push(delta_event);
        }

        events
    }

    fn is_thinking_block_open(&self) -> bool {
        self.thinking_block_index
            .is_some_and(|idx| self.state_manager.is_block_open_of_type(idx, "thinking"))
    }

    fn close_open_text_block(&mut self) -> Vec<SseEvent> {
        let Some(idx) = self.text_block_index else {
            return Vec::new();
        };
        if !self.state_manager.is_block_open_of_type(idx, "text") {
            self.text_block_index = None;
            return Vec::new();
        }
        self.text_block_index = None;
        self.state_manager
            .handle_content_block_stop(idx)
            .into_iter()
            .collect()
    }

    fn ensure_thinking_block(&mut self) -> Vec<SseEvent> {
        if self.is_thinking_block_open() {
            return Vec::new();
        }

        let mut events = Vec::new();
        let buffered = std::mem::take(&mut self.thinking_buffer);
        if !buffered.trim().is_empty() {
            events.extend(self.create_text_delta_events(&buffered));
        }
        events.extend(self.close_open_text_block());

        let idx = self.state_manager.next_block_index();
        self.thinking_block_index = Some(idx);
        self.thinking_extracted = true;
        events.extend(self.state_manager.handle_content_block_start(
            idx,
            "thinking",
            json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": {
                    "type": "thinking",
                    "thinking": ""
                }
            }),
        ));
        events
    }

    fn close_open_thinking_block(&mut self) -> Vec<SseEvent> {
        let Some(idx) = self.thinking_block_index else {
            return Vec::new();
        };
        if !self.state_manager.is_block_open_of_type(idx, "thinking") {
            return Vec::new();
        }

        let mut events = vec![self.create_thinking_delta_event(idx, "")];
        // signature 只能来自 Kiro 原生 reasoningContentEvent。上游没有给出时
        // 省略 signature_delta，不伪造可能被下游误当成 Anthropic 签名的值。
        if let Some(signature) = self.pending_thinking_signature.take() {
            events.push(self.create_signature_delta_event_with(idx, &signature));
        }
        if let Some(stop_event) = self.state_manager.handle_content_block_stop(idx) {
            events.push(stop_event);
        }
        events
    }

    fn process_reasoning_content(
        &mut self,
        reasoning: &crate::kiro::model::events::ReasoningContentEvent,
    ) -> Vec<SseEvent> {
        // 原生 reasoningContentEvent 不会经过 process_assistant_response，必须在这里做同一
        // 次熔断；这正是 `33` 洪水绕过旧保护的路径。
        //
        // thinking 未启用时直接丢弃，**不得降级为普通 text**：上游即使在未收到
        // effort 的情况下也可能自行开启 reasoning，若把推理原文包装成
        // `{"type":"text"}` 返回，客户端下一轮回传时其类型已是 text，任何
        // thinking 过滤都拦不住，会原样进入 assistantResponseMessage.content
        // 并再次触发上游 REASONING_EXTRACTION 拒答。
        if !self.thinking_enabled {
            use crate::admin::trace_db::returned_thinking_mode as rtm;
            if let Some(text) = reasoning.text.as_deref() {
                self.record_returned_thinking(rtm::SUPPRESSED, text);
            }
            if let Some(redacted) = reasoning.redacted_content.as_deref() {
                self.record_returned_thinking(rtm::SUPPRESSED, redacted);
            }
            return Vec::new();
        }

        let filtered_text = reasoning
            .text
            .as_deref()
            .filter(|text| !text.is_empty())
            .map(|text| self.repeat_guard_filter(text));

        let mut events = Vec::new();

        if let Some(signature) = reasoning.signature.as_deref()
            && !signature.is_empty()
        {
            self.pending_thinking_signature = Some(signature.to_string());
        }

        if let Some(text) = filtered_text.as_deref()
            && !text.is_empty()
        {
            self.output_thinking.push_str(text);
            self.record_returned_thinking(
                crate::admin::trace_db::returned_thinking_mode::NATIVE,
                text,
            );
            self.refresh_output_tokens();
            events.extend(self.ensure_thinking_block());
            if let Some(idx) = self.thinking_block_index {
                events.push(self.create_thinking_delta_event(idx, text));
            }
        }

        if let Some(redacted) = reasoning.redacted_content.as_deref()
            && !redacted.is_empty()
        {
            self.output_aux_tokens += 8;
            self.record_returned_thinking(
                crate::admin::trace_db::returned_thinking_mode::REDACTED,
                redacted,
            );
            self.refresh_output_tokens();
            events.extend(self.create_redacted_thinking_events(redacted));
        }

        events
    }

    fn create_redacted_thinking_events(&mut self, data: &str) -> Vec<SseEvent> {
        let mut events = self.close_open_thinking_block();
        events.extend(self.close_open_text_block());

        let idx = self.state_manager.next_block_index();
        events.extend(self.state_manager.handle_content_block_start(
            idx,
            "redacted_thinking",
            json!({
                "type": "content_block_start",
                "index": idx,
                "content_block": {
                    "type": "redacted_thinking",
                    "data": data
                }
            }),
        ));
        if let Some(stop_event) = self.state_manager.handle_content_block_stop(idx) {
            events.push(stop_event);
        }
        events
    }

    /// 从 `<thinking>` 标签提取出的思考：记账后生成 thinking_delta
    fn emit_tag_thinking(&mut self, index: i32, thinking: &str) -> SseEvent {
        self.record_returned_thinking(
            crate::admin::trace_db::returned_thinking_mode::TAG,
            thinking,
        );
        self.create_thinking_delta_event(index, thinking)
    }

    /// 记录上游实际返回的思考形式与字符数（优先级 native > redacted > tag > suppressed）
    fn record_returned_thinking(&mut self, mode: &'static str, text: &str) {
        use crate::admin::trace_db::returned_thinking_mode as rtm;
        let chars = text.chars().count() as u64;
        if chars == 0 {
            return;
        }
        self.returned_thinking_chars = self.returned_thinking_chars.saturating_add(chars);
        let priority = |m: &str| match m {
            rtm::NATIVE => 4,
            rtm::REDACTED => 3,
            rtm::TAG => 2,
            rtm::SUPPRESSED => 1,
            _ => 0,
        };
        if self
            .returned_thinking_mode
            .is_none_or(|cur| priority(mode) > priority(cur))
        {
            self.returned_thinking_mode = Some(mode);
        }
    }

    /// 上游实际返回的思考形式与字符数（trace 落库用）
    pub fn returned_thinking(&self) -> (&'static str, u64) {
        match self.returned_thinking_mode {
            Some(mode) => (mode, self.returned_thinking_chars),
            None => (crate::admin::trace_db::returned_thinking_mode::NONE, 0),
        }
    }

    /// 当前判定的最终 stop_reason（trace 落库用）
    pub fn final_stop_reason(&self) -> String {
        self.state_manager.get_stop_reason()
    }

    /// 创建 thinking_delta 事件
    fn create_thinking_delta_event(&self, index: i32, thinking: &str) -> SseEvent {
        SseEvent::new(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": index,
                "delta": {
                    "type": "thinking_delta",
                    "thinking": thinking
                }
            }),
        )
    }

    /// 透传 Kiro 原生 reasoningContentEvent 中的 signature。
    fn create_signature_delta_event_with(&self, index: i32, signature: &str) -> SseEvent {
        SseEvent::new(
            "content_block_delta",
            json!({
                "type": "content_block_delta",
                "index": index,
                "delta": {
                    "type": "signature_delta",
                    "signature": signature,
                }
            }),
        )
    }

    /// 一次性发出完整工具调用：需要参数改写的旧兼容工具与 `<invoke>` 文本捞回走这里。
    ///
    /// 块索引按 `completed.id` 复用/分配（结构化按 tool_use_id 复用；invoke 合成用新 id 故新分配），
    /// 依次发 `content_block_start{name, input:{}}` → 单个完整 `input_json_delta` → `content_block_stop`。
    fn emit_completed_tool_use(&mut self, completed: CompletedToolUse) -> Vec<SseEvent> {
        let input = serde_json::to_string(&completed.input).unwrap_or_else(|_| "{}".to_string());
        let (block_index, mut events) = self.start_tool_use(&completed.id, &completed.name);
        events.extend(self.emit_tool_input_fragment(block_index, &input));
        if let Some(stop_event) = self.state_manager.handle_content_block_stop(block_index) {
            events.push(stop_event);
        }
        events
    }

    /// 打开（或复用）tool_use 块。首次打开时把工具名计入输出 token。
    fn start_tool_use(&mut self, id: &str, name: &str) -> (i32, Vec<SseEvent>) {
        self.state_manager.set_has_tool_use(true);
        if let Some(&index) = self.tool_block_indices.get(id) {
            return (index, Vec::new());
        }
        let block_index = self.state_manager.next_block_index();
        self.tool_block_indices.insert(id.to_string(), block_index);
        self.output_aux_tokens += estimate_tokens(name);
        self.refresh_output_tokens();
        let events = self.state_manager.handle_content_block_start(
            block_index,
            "tool_use",
            json!({
                "type": "content_block_start",
                "index": block_index,
                "content_block": {
                    "type": "tool_use",
                    "id": id,
                    "name": name,
                    "input": {}
                }
            }),
        );
        (block_index, events)
    }

    /// 发出一片 `input_json_delta`。输出 token 按该块累计内容重算差值。
    fn emit_tool_input_fragment(&mut self, block_index: i32, fragment: &str) -> Vec<SseEvent> {
        if fragment.is_empty() {
            return Vec::new();
        }
        let streamed = self.tool_input_streamed.entry(block_index).or_default();
        let previous = estimate_tokens(streamed);
        streamed.push_str(fragment);
        let current = estimate_tokens(streamed);
        self.output_aux_tokens += current - previous;
        self.refresh_output_tokens();
        self.state_manager
            .handle_content_block_delta(
                block_index,
                json!({
                    "type": "content_block_delta",
                    "index": block_index,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": fragment
                    }
                }),
            )
            .into_iter()
            .collect()
    }

    /// 处理工具使用事件
    fn process_tool_use(
        &mut self,
        tool_use: &crate::kiro::model::events::ToolUseEvent,
    ) -> Vec<SseEvent> {
        let mut events = Vec::new();

        self.state_manager.set_has_tool_use(true);

        if self.is_thinking_block_open() && !self.in_thinking_block {
            events.extend(self.close_open_thinking_block());
        }

        // tool_use 必须发生在 thinking 结束之后。
        // 但当 `</thinking>` 后面没有 `\n\n`（例如紧跟 tool_use 或流结束）时，
        // thinking 结束标签会滞留在 thinking_buffer，导致后续 flush 时把 `</thinking>` 当作内容输出。
        // 这里在开始 tool_use block 前做一次“边界场景”的结束标签识别与过滤。
        if self.thinking_enabled && self.in_thinking_block {
            if let Some(end_pos) = find_real_thinking_end_tag_at_buffer_end(&self.thinking_buffer) {
                let thinking_content = self.thinking_buffer[..end_pos].to_string();
                let thinking_content = self.repeat_guard_filter(&thinking_content);
                if !thinking_content.is_empty() {
                    if let Some(thinking_index) = self.thinking_block_index {
                        events.push(
                            self.emit_tag_thinking(thinking_index, &thinking_content),
                        );
                    }
                }

                // 结束 thinking 块
                self.in_thinking_block = false;
                self.thinking_extracted = true;

                if let Some(thinking_index) = self.thinking_block_index {
                    // 先发送空的 thinking_delta
                    events.push(self.create_thinking_delta_event(thinking_index, ""));
                    // 再发送 content_block_stop
                    if let Some(stop_event) =
                        self.state_manager.handle_content_block_stop(thinking_index)
                    {
                        events.push(stop_event);
                    }
                }

                // 把结束标签后的内容当作普通文本（通常为空或空白）
                let after_pos = end_pos + "</thinking>".len();
                let remaining = self.thinking_buffer[after_pos..].trim_start().to_string();
                self.thinking_buffer.clear();
                if !remaining.is_empty() {
                    events.extend(self.create_text_delta_events(&remaining));
                }
            }
        }

        // thinking 模式下，process_content_with_thinking 可能会为了探测 `<thinking>` 而暂存一小段尾部文本。
        // 如果此时直接开始 tool_use，状态机会自动关闭 text block，导致这段"待输出文本"看起来被 tool_use 吞掉。
        // 约束：只在尚未进入 thinking block、且 thinking 尚未被提取时，将缓冲区当作普通文本 flush。
        if self.thinking_enabled
            && !self.in_thinking_block
            && !self.thinking_extracted
            && !self.thinking_buffer.is_empty()
        {
            let buffered = std::mem::take(&mut self.thinking_buffer);
            events.extend(self.create_text_delta_events(&buffered));
        }

        // 不需要参数改写的工具逐片转发 `input_json_delta`，同时由累积器校验完整 JSON；
        // 需要改写的旧兼容工具（claude-code 模式的 Write / Edit / Bash ...）仍等完整后
        // 一次性发出。半截 / 非法 JSON 记为错误，收尾时不关闭工具块、直接发 error。
        let pending = self.tool_json_accumulator.buffers.get(&tool_use.tool_use_id);
        let kiro_name = pending
            .map(|(name, _)| name.as_str())
            .filter(|name| !name.is_empty())
            .unwrap_or(&tool_use.name)
            .to_string();
        let stream_input = !kiro_name.is_empty()
            && !super::converter::tool_input_needs_rewrite(&kiro_name, &self.tool_name_map);
        let empty_input = pending.is_none_or(|(_, input)| input.trim().is_empty())
            && tool_use.input.trim().is_empty();
        // 之前因工具名未到或参数全为空白而暂存、尚未发出的前缀。
        let held_prefix =
            if stream_input && !self.tool_block_indices.contains_key(&tool_use.tool_use_id) {
                pending.map(|(_, input)| input.clone()).unwrap_or_default()
            } else {
                String::new()
            };

        let completed = match self
            .tool_json_accumulator
            .push(tool_use, &self.tool_name_map)
        {
            Ok(completed) => completed,
            Err(e) => {
                tracing::error!("{}", e);
                self.tool_json_error = Some(e);
                self.state_manager.set_stop_reason("error");
                return events;
            }
        };

        if stream_input && (!empty_input || completed.is_some()) {
            let client_name = self
                .tool_name_map
                .get(&kiro_name)
                .unwrap_or(&kiro_name)
                .clone();
            let (index, start_events) = self.start_tool_use(&tool_use.tool_use_id, &client_name);
            events.extend(start_events);
            events.extend(self.emit_tool_input_fragment(index, &held_prefix));
            events.extend(self.emit_tool_input_fragment(index, &tool_use.input));
            if completed.is_some() {
                if empty_input {
                    events.extend(self.emit_tool_input_fragment(index, "{}"));
                }
                if let Some(stop) = self.state_manager.handle_content_block_stop(index) {
                    events.push(stop);
                }
            }
        } else if let Some(completed) = completed {
            events.extend(self.emit_completed_tool_use(completed));
        }
        events
    }

    /// 生成正常 EOF 的最终事件序列。
    pub fn generate_final_events(&mut self) -> Vec<SseEvent> {
        self.generate_final_events_with_empty_policy(true)
    }

    /// 上游读取中断时的收尾。中断已有更准确的错误原因，不应再误报为空响应。
    pub fn generate_interrupted_final_events(&mut self) -> Vec<SseEvent> {
        self.generate_final_events_with_empty_policy(false)
    }

    fn generate_final_events_with_empty_policy(
        &mut self,
        reject_empty_completion: bool,
    ) -> Vec<SseEvent> {
        let mut events = Vec::new();

        // 收尾：flush <tool_use> XML 过滤器的残留（截断的未闭合块会被丢弃），
        // 走同一文本路径，交由后续 thinking / invoke 缓冲一并 flush。
        let leftover = self.tool_use_xml_filter.finish();
        if !leftover.is_empty() {
            if self.thinking_enabled {
                events.extend(self.process_content_with_thinking(&leftover));
            } else {
                events.extend(self.create_text_delta_events(&leftover));
            }
        }

        if self.is_thinking_block_open() && !self.in_thinking_block {
            events.extend(self.close_open_thinking_block());
        }

        // Flush thinking_buffer 中的剩余内容
        if self.thinking_enabled && !self.thinking_buffer.is_empty() {
            if self.in_thinking_block {
                // 末尾可能残留 `</thinking>`（例如紧跟 tool_use 或流结束），需要在 flush 时过滤掉结束标签。
                if let Some(end_pos) =
                    find_real_thinking_end_tag_at_buffer_end(&self.thinking_buffer)
                {
                    let thinking_content = self.thinking_buffer[..end_pos].to_string();
                    let thinking_content = self.repeat_guard_filter(&thinking_content);
                    if !thinking_content.is_empty() {
                        if let Some(thinking_index) = self.thinking_block_index {
                            events.push(
                                self.emit_tag_thinking(thinking_index, &thinking_content),
                            );
                        }
                    }

                    // 关闭 thinking 块：先发送空的 thinking_delta，再发送 content_block_stop
                    if let Some(thinking_index) = self.thinking_block_index {
                        events.push(self.create_thinking_delta_event(thinking_index, ""));
                        if let Some(stop_event) =
                            self.state_manager.handle_content_block_stop(thinking_index)
                        {
                            events.push(stop_event);
                        }
                    }

                    // 把结束标签后的内容当作普通文本（通常为空或空白）
                    let after_pos = end_pos + "</thinking>".len();
                    let remaining = self.thinking_buffer[after_pos..].trim_start().to_string();
                    self.thinking_buffer.clear();
                    self.in_thinking_block = false;
                    self.thinking_extracted = true;
                    if !remaining.is_empty() {
                        events.extend(self.create_text_delta_events(&remaining));
                    }
                } else {
                    // 如果还在 thinking 块内，发送剩余内容作为 thinking_delta
                    let thinking_buffer = self.thinking_buffer.clone();
                    let thinking_buffer = self.repeat_guard_filter(&thinking_buffer);
                    if let Some(thinking_index) = self.thinking_block_index {
                        events.push(
                            self.emit_tag_thinking(thinking_index, &thinking_buffer),
                        );
                    }
                    // 关闭 thinking 块：先发送空的 thinking_delta，再发送 content_block_stop
                    if let Some(thinking_index) = self.thinking_block_index {
                        // 先发送空的 thinking_delta
                        events.push(self.create_thinking_delta_event(thinking_index, ""));
                        // 再发送 content_block_stop
                        if let Some(stop_event) =
                            self.state_manager.handle_content_block_stop(thinking_index)
                        {
                            events.push(stop_event);
                        }
                    }
                }
            } else {
                // 否则发送剩余内容作为 text_delta
                let buffer_content = self.thinking_buffer.clone();
                events.extend(self.create_text_delta_events(&buffer_content));
            }
            self.thinking_buffer.clear();
        }

        // 只产生了 thinking 块的一轮：终止原因以上游原生 stopReason 为准（见
        // process_kiro_event 的 Metadata 分支）。没有截断信号时按 end_turn 正常结束，
        // 不再伪造 max_tokens，也不补空格正文。
        let refused = self.state_manager.is_refused();
        let only_thinking = self.thinking_enabled
            && self.thinking_block_index.is_some()
            && !self.state_manager.has_non_thinking_blocks();
        if refused {
            // 拒答：只有本轮没有任何正文 / 工具调用时才把说明写成可见文本，
            // 让不认识 `stop_details` 的客户端也能看到原因；已有输出时只靠
            // `stop_reason` + `stop_details` 表达，不往半截回答后面追加文案。
            // 用「是否真的发出过 tool_use 块」判断，而不是 has_tool_use：后者在收到
            // 第一个参数分片时就置位，被拒答打断的半截调用并没有发给客户端。
            let no_visible_output =
                self.output_text.trim().is_empty() && self.tool_block_indices.is_empty();
            if only_thinking || no_visible_output {
                let explanation = self
                    .refusal_explanation
                    .take()
                    .unwrap_or_else(|| UPSTREAM_REFUSAL_MESSAGE.to_string());
                self.output_text.push_str(&explanation);
                self.refresh_output_tokens();
                events.extend(self.create_text_delta_events(&explanation));
            }
        }

        // Flush invoke 嗅探缓冲区的残留：先再嗅探一次完整块（万一最后一块就是完整 invoke），
        // 剩下的走 emit_text_delta_raw flush 出去（防尾字节丢）。
        if !self.invoke_sniff_buffer.is_empty() {
            events.extend(self.drain_invoke_sniff_buffer(true));
        }

        // 收尾检查工具调用累积器：若仍有 tool_use 从未收到 stop=true（上游在参数
        // 写到一半时截断），记为错误。process_tool_use 中已置位的错误保持不变。
        if refused {
            // 拒答可能打断在工具调用中途：丢弃未完成的调用，不当作上游 JSON 错误上报，
            // 否则客户端收到的是可重试的 error 而不是 refusal。
            self.tool_json_error = None;
            // 参数已经部分转发的调用无法撤回，也不能关闭它让客户端执行：以
            // permission_error 终止，客户端应丢弃这段参数。
            if self.state_manager.has_open_tool_use_block() {
                self.tool_stream_refused = true;
                events.extend(
                    self.generate_error_events("permission_error", TOOL_STREAM_REFUSAL_MESSAGE),
                );
                return events;
            }
        } else if self.tool_json_error.is_none()
            && let Err(e) = self.tool_json_accumulator.finish()
        {
            tracing::error!("{}", e);
            self.tool_json_error = Some(e);
            self.state_manager.set_stop_reason("error");
        }

        // 工具调用 JSON 错误：不发 message_delta / message_stop，也不关闭工具块，
        // 直接以 error 结束（实时流已返回 200，无法再改状态码）。
        if let Some(err) = &self.tool_json_error {
            let (error_type, message) = (err.error_type(), err.message());
            events.extend(self.generate_error_events(error_type, &message));
            return events;
        }

        // HTTP 200 / 事件流 EOF 不等于模型成功生成了回复。若上游仅发送 usage、
        // context 等元数据而没有任何 assistant 内容，必须以 SSE error 结束；继续
        // 发送 message_stop 会让 Claude Code 错误地产生 success + result=""。
        if reject_empty_completion
            && self.tool_json_error.is_none()
            && self.state_manager.get_stop_reason() == "end_turn"
            && !self.has_meaningful_output()
        {
            self.empty_completion_error = true;
            tracing::warn!("上游事件流正常结束，但没有产生任何 assistant 内容");
            events.push(SseEvent::new(
                "error",
                json!({
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "message": UPSTREAM_EMPTY_COMPLETION_MESSAGE
                    }
                }),
            ));
            return events;
        }

        // 互斥口径：total 真值（contextUsage 优先）− 缓存覆盖 = 未缓存的 input。
        let usage = self.resolved_cache_usage();

        // 生成最终事件（message_delta + message_stop）
        events.extend(self.state_manager.generate_final_events(
            usage.input,
            self.output_tokens,
            usage.creation,
            usage.read,
            usage.creation_5m,
            usage.creation_1h,
        ));

        events
    }
}

/// 简单的 token 估算（中英文字符混合）
///
/// 公开供 cache_meter 等模块复用同一估算口径。
pub fn estimate_tokens(text: &str) -> i32 {
    crate::token::estimate_approx_tokens(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usage_of<'a>(events: &'a [SseEvent], name: &str) -> &'a serde_json::Value {
        let event = events
            .iter()
            .find(|event| event.event == name)
            .unwrap_or_else(|| panic!("缺少 {name} 事件"));
        if name == "message_start" {
            &event.data["message"]["usage"]
        } else {
            &event.data["usage"]
        }
    }

    /// 60% 的 prompt 被缓存覆盖，其中一半是读取、一半是新建。
    fn ctx_with_cache(model: &str, estimated_total: i32) -> StreamContext {
        let mut ctx = StreamContext::new_with_thinking(
            model,
            estimated_total,
            false,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let mut cache_usage = crate::anthropic::cache_metering::CacheUsage::default();
        cache_usage.cache_read = 300;
        cache_usage.cache_covered_est = 600;
        cache_usage.prompt_total_est = 1_000;
        ctx.cache_usage = cache_usage;
        ctx
    }

    const USAGE_INPUT_FIELDS: [&str; 3] = [
        "input_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    ];

    #[test]
    fn message_start_without_cache_reports_whole_estimate_as_input() {
        let mut ctx = StreamContext::new_with_thinking(
            "claude-sonnet-4-5",
            1_000,
            false,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let events = ctx.generate_initial_events();
        let usage = usage_of(&events, "message_start");

        assert_eq!(usage["input_tokens"], 1_000);
        assert_eq!(usage["cache_creation_input_tokens"], 0);
        assert_eq!(usage["cache_read_input_tokens"], 0);
        assert_eq!(usage["cache_creation"]["ephemeral_5m_input_tokens"], 0);
        assert_eq!(usage["cache_creation"]["ephemeral_1h_input_tokens"], 0);
    }

    /// 回归：message_start 曾把整个估算总量报成 input_tokens、缓存字段写死 0，
    /// 而 message_delta 报的是扣掉缓存之后的 input，两处差出整个缓存前缀。
    #[test]
    fn message_start_splits_estimate_by_cache_coverage() {
        let mut ctx = ctx_with_cache("claude-sonnet-4-5", 1_000);
        let events = ctx.generate_initial_events();
        let usage = usage_of(&events, "message_start");

        assert_eq!(usage["input_tokens"], 400);
        assert_eq!(usage["cache_read_input_tokens"], 300);
        assert_eq!(usage["cache_creation_input_tokens"], 300);
        assert_eq!(usage["cache_creation"]["ephemeral_5m_input_tokens"], 300);
        assert_eq!(usage["cache_creation"]["ephemeral_1h_input_tokens"], 0);
    }

    /// 上游没有下发 contextUsage 时，收尾总量回退到同一个估算值，两处必须逐项相等。
    #[test]
    fn message_start_equals_message_delta_without_context_usage() {
        let mut ctx = ctx_with_cache("claude-sonnet-4-5", 1_000);
        let mut events = ctx.generate_initial_events();
        events.extend(ctx.process_assistant_response("hello"));
        events.extend(ctx.generate_final_events());

        let start = usage_of(&events, "message_start");
        let delta = usage_of(&events, "message_delta");
        for field in USAGE_INPUT_FIELDS {
            assert_eq!(start[field], delta[field], "{field}");
        }
        assert_eq!(start["cache_creation"], delta["cache_creation"]);
    }

    /// message_start 的总量取按模型系数的估算值；收尾在 contextUsage 缺失时
    /// 仍回退到统一系数的估算值，不受 message_start 口径影响。
    #[test]
    fn message_start_uses_by_model_estimate_and_fallback_keeps_uniform_estimate() {
        // 1554 是任意的「按模型估算」值，只验证 message_start 取它、收尾不取它
        let mut ctx = ctx_with_cache("claude-opus-5-5", 1_000);
        ctx.message_start_input_tokens = 1_554;
        let mut events = ctx.generate_initial_events();
        events.extend(ctx.process_assistant_response("hello"));
        events.extend(ctx.generate_final_events());

        let total = |usage: &serde_json::Value| -> i64 {
            USAGE_INPUT_FIELDS
                .iter()
                .map(|field| usage[*field].as_i64().unwrap())
                .sum()
        };
        let start = usage_of(&events, "message_start");
        assert_eq!(total(start), 1_554);
        // 60% 被缓存覆盖，读取和新建各半：1554 × 0.6 = 932.4 → 932
        assert_eq!(start["input_tokens"], 622);
        assert_eq!(start["cache_read_input_tokens"], 466);
        assert_eq!(start["cache_creation_input_tokens"], 466);

        let delta = usage_of(&events, "message_delta");
        assert_eq!(total(delta), 1_000);
        assert_eq!(delta["input_tokens"], 400);
    }

    /// 上游下发 contextUsage 后，收尾总量换成上游换算值；两处只差总量，拆分比例相同。
    #[test]
    fn message_start_and_message_delta_share_split_ratio_with_context_usage() {
        let mut ctx = ctx_with_cache("claude-sonnet-4-5", 1_000);
        let mut events = ctx.generate_initial_events();
        events.extend(ctx.process_assistant_response("hello"));
        // 200_000 * 3% = 6_000 已占用，扣 4_300 固定开销和输出后约 1_698。
        events.extend(ctx.process_kiro_event(&Event::ContextUsage(
            crate::kiro::model::events::ContextUsageEvent {
                context_usage_percentage: 3.0,
            },
        )));
        events.extend(ctx.generate_final_events());

        let total = |usage: &serde_json::Value| -> i64 {
            USAGE_INPUT_FIELDS
                .iter()
                .map(|field| usage[*field].as_i64().unwrap())
                .sum()
        };
        let start = usage_of(&events, "message_start");
        let delta = usage_of(&events, "message_delta");
        let (start_total, delta_total) = (total(start), total(delta));

        assert_eq!(start_total, 1_000);
        assert!(
            (1_690..=1_700).contains(&delta_total),
            "delta_total={delta_total}"
        );
        for field in USAGE_INPUT_FIELDS {
            let start_share = start[field].as_i64().unwrap() as f64 / start_total as f64;
            let delta_share = delta[field].as_i64().unwrap() as f64 / delta_total as f64;
            assert!(
                (start_share - delta_share).abs() < 0.002,
                "{field}: start={start_share} delta={delta_share}"
            );
        }
    }

    #[test]
    fn empty_completion_emits_api_error_instead_of_success() {
        let mut ctx = StreamContext::new_with_thinking(
            "claude-opus-5",
            10,
            false,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let _ = ctx.generate_initial_events();

        let final_events = ctx.generate_final_events();

        assert!(ctx.has_empty_completion_error());
        assert_eq!(final_events.len(), 1);
        assert_eq!(final_events[0].event, "error");
        assert_eq!(final_events[0].data["error"]["type"], "api_error");
        assert_eq!(
            final_events[0].data["error"]["message"],
            UPSTREAM_EMPTY_COMPLETION_MESSAGE
        );
        assert!(
            final_events
                .iter()
                .all(|event| event.event != "message_stop"),
            "空响应不能再以正常 message_stop 结束"
        );
    }

    #[test]
    fn non_empty_completion_keeps_normal_message_stop() {
        let mut ctx = StreamContext::new_with_thinking(
            "claude-opus-5",
            10,
            false,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let _ = ctx.generate_initial_events();
        let mut response = crate::kiro::model::events::AssistantResponseEvent::default();
        response.content = "visible response".to_string();
        let _ = ctx.process_kiro_event(&Event::AssistantResponse(response));

        let final_events = ctx.generate_final_events();

        assert!(!ctx.has_empty_completion_error());
        assert!(
            final_events
                .iter()
                .any(|event| event.event == "message_stop")
        );
        assert!(final_events.iter().all(|event| event.event != "error"));
    }

    #[test]
    fn content_filtered_metadata_becomes_visible_refusal() {
        let mut ctx = StreamContext::new_with_thinking(
            "claude-opus-5",
            10,
            false,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let _ = ctx.generate_initial_events();
        let metadata = serde_json::from_value::<crate::kiro::model::events::MetadataEvent>(
            serde_json::json!({
                "stopDetails": {
                    "refusal": {
                        "category": "CYBER",
                        "explanation": "The selected model cannot continue this conversation."
                    }
                },
                "stopReason": "CONTENT_FILTERED"
            }),
        )
        .unwrap();

        let mut events = ctx.process_kiro_event(&Event::Metadata(metadata));
        events.extend(ctx.generate_final_events());

        assert!(!ctx.has_empty_completion_error());
        assert!(events.iter().any(|event| {
            event.event == "content_block_delta"
                && event.data["delta"]["text"]
                    == "The selected model cannot continue this conversation."
        }));
        assert!(events.iter().any(|event| {
            event.event == "message_delta" && event.data["delta"]["stop_reason"] == "refusal"
        }));
        assert!(events.iter().any(|event| event.event == "message_stop"));
        assert!(events.iter().all(|event| event.event != "error"));
    }

    // ---- 拒答终态与 stop_details ----

    fn refusal_metadata(refusal: serde_json::Value) -> Event {
        Event::Metadata(
            serde_json::from_value(serde_json::json!({
                "stopReason": "CONTENT_FILTERED",
                "stopDetails": { "refusal": refusal }
            }))
            .unwrap(),
        )
    }

    fn cyber_refusal() -> Event {
        refusal_metadata(serde_json::json!({
            "category": "CYBER",
            "explanation": "Blocked by policy."
        }))
    }

    fn refusal_ctx(thinking: bool) -> StreamContext {
        StreamContext::new_with_thinking(
            "claude-opus-5",
            10,
            thinking,
            HashMap::new(),
            std::collections::HashSet::new(),
        )
    }

    fn message_delta(events: &[SseEvent]) -> &serde_json::Value {
        &events
            .iter()
            .find(|event| event.event == "message_delta")
            .expect("message_delta must be emitted")
            .data["delta"]
    }

    #[test]
    fn refusal_emits_anthropic_stop_details_in_message_delta() {
        let mut ctx = refusal_ctx(false);
        let mut events = ctx.generate_initial_events();
        events.extend(ctx.process_kiro_event(&cyber_refusal()));
        events.extend(ctx.generate_final_events());

        let delta = message_delta(&events);
        assert_eq!(delta["stop_reason"], "refusal");
        assert_eq!(
            delta["stop_details"],
            serde_json::json!({
                "type": "refusal",
                "category": "cyber",
                "explanation": "Blocked by policy."
            })
        );
    }

    #[test]
    fn refusal_without_details_omits_stop_details_and_uses_default_text() {
        let mut ctx = refusal_ctx(false);
        let mut events = ctx.generate_initial_events();
        events.extend(ctx.process_kiro_event(&refusal_metadata(serde_json::json!({}))));
        events.extend(ctx.generate_final_events());

        let delta = message_delta(&events);
        assert_eq!(delta["stop_reason"], "refusal");
        assert!(delta.get("stop_details").is_none());
        assert_eq!(collect_text_content(&events), UPSTREAM_REFUSAL_MESSAGE);
    }

    #[test]
    fn normal_completion_has_no_stop_details() {
        let mut ctx = refusal_ctx(false);
        let mut events = ctx.generate_initial_events();
        events.extend(ctx.process_assistant_response("hello"));
        events.extend(ctx.generate_final_events());

        let delta = message_delta(&events);
        assert_eq!(delta["stop_reason"], "end_turn");
        assert!(delta.get("stop_details").is_none());
    }

    #[test]
    fn refusal_is_terminal_against_later_context_and_length_events() {
        let mut ctx = refusal_ctx(false);
        let mut events = ctx.generate_initial_events();
        events.extend(ctx.process_kiro_event(&cyber_refusal()));
        events.extend(ctx.process_kiro_event(&Event::ContextUsage(
            crate::kiro::model::events::ContextUsageEvent {
                context_usage_percentage: 100.0,
            },
        )));
        events.extend(ctx.process_kiro_event(&Event::Exception {
            exception_type: "ContentLengthExceededException".to_string(),
            message: "too long".to_string(),
        }));
        events.extend(ctx.generate_final_events());

        let delta = message_delta(&events);
        assert_eq!(delta["stop_reason"], "refusal");
        assert_eq!(delta["stop_details"]["category"], "cyber");
    }

    #[test]
    fn refusal_after_partial_text_does_not_append_explanation() {
        let mut ctx = refusal_ctx(false);
        let mut events = ctx.generate_initial_events();
        events.extend(ctx.process_assistant_response("Here is the first half"));
        events.extend(ctx.process_kiro_event(&cyber_refusal()));
        events.extend(ctx.generate_final_events());

        assert_eq!(collect_text_content(&events), "Here is the first half");
        let delta = message_delta(&events);
        assert_eq!(delta["stop_reason"], "refusal");
        assert_eq!(delta["stop_details"]["explanation"], "Blocked by policy.");
    }

    #[test]
    fn refusal_with_only_thinking_surfaces_explanation_not_max_tokens() {
        let mut ctx = refusal_ctx(true);
        let mut events = ctx.generate_initial_events();
        events.extend(ctx.process_kiro_event(&Event::ReasoningContent(
            crate::kiro::model::events::ReasoningContentEvent {
                text: Some("thinking about it".to_string()),
                signature: Some("sig".to_string()),
                redacted_content: None,
            },
        )));
        events.extend(ctx.process_kiro_event(&cyber_refusal()));
        events.extend(ctx.generate_final_events());

        assert_eq!(message_delta(&events)["stop_reason"], "refusal");
        assert_eq!(collect_text_content(&events), "Blocked by policy.");
        assert!(events.iter().all(|event| event.event != "error"));
    }

    #[test]
    fn refusal_mid_streamed_tool_call_ends_with_permission_error() {
        let mut ctx = refusal_ctx(false);
        let mut events = ctx.generate_initial_events();
        // 参数只写了一半、从未收到 stop=true；raw 工具的首片已经转发。
        events.extend(ctx.process_kiro_event(&Event::ToolUse(tool_evt(
            "toolu_half",
            "my_tool",
            r#"{"path":"/tm"#,
            false,
        ))));
        events.extend(ctx.process_kiro_event(&cyber_refusal()));
        events.extend(ctx.generate_final_events());

        assert!(ctx.tool_json_error_message().is_none());
        assert_eq!(
            ctx.tool_stream_refusal_message(),
            Some(TOOL_STREAM_REFUSAL_MESSAGE)
        );
        let error = events.last().unwrap();
        assert_eq!(error.event, "error");
        assert_eq!(error.data["error"]["type"], "permission_error");
        let tool_index = tool_block_index(&events, "toolu_half");
        assert!(!has_block_stop(&events, tool_index), "半截工具块不得被关闭");
        assert!(events.iter().all(|event| event.event != "message_stop"));
    }

    #[test]
    fn refusal_mid_rewritten_tool_call_drops_the_call_without_json_error() {
        // claude-code 模式的内置工具需要参数改写，不逐片转发：被拒答打断时客户端
        // 从未看到这个调用，仍按普通拒答结束。
        let mut map = HashMap::new();
        map.insert("fs_write".to_string(), "Write".to_string());
        let mut ctx = StreamContext::new_with_thinking(
            "claude-opus-5",
            10,
            false,
            map,
            std::collections::HashSet::new(),
        );
        let mut events = ctx.generate_initial_events();
        events.extend(ctx.process_kiro_event(&Event::ToolUse(tool_evt(
            "toolu_half",
            "fs_write",
            r#"{"path":"/tm"#,
            false,
        ))));
        events.extend(ctx.process_kiro_event(&cyber_refusal()));
        events.extend(ctx.generate_final_events());

        assert!(ctx.tool_json_error_message().is_none());
        assert!(ctx.tool_stream_refusal_message().is_none());
        assert!(events.iter().all(|event| event.event != "error"));
        assert!(events.iter().all(|event| {
            event.event != "content_block_start"
                || event.data["content_block"]["type"] != "tool_use"
        }));
        assert_eq!(message_delta(&events)["stop_reason"], "refusal");
        assert_eq!(collect_text_content(&events), "Blocked by policy.");
        assert!(events.iter().any(|event| event.event == "message_stop"));
    }

    fn tool_block_index(events: &[SseEvent], id: &str) -> serde_json::Value {
        events
            .iter()
            .find(|e| e.event == "content_block_start" && e.data["content_block"]["id"] == id)
            .unwrap_or_else(|| panic!("缺少 tool_use {id} 的 content_block_start"))
            .data["index"]
            .clone()
    }

    fn has_block_stop(events: &[SseEvent], index: serde_json::Value) -> bool {
        events
            .iter()
            .any(|e| e.event == "content_block_stop" && e.data["index"] == index)
    }

    fn streamed_tool_input(events: &[SseEvent], index: &serde_json::Value) -> Vec<String> {
        events
            .iter()
            .filter(|e| {
                e.event == "content_block_delta"
                    && &e.data["index"] == index
                    && e.data["delta"]["type"] == "input_json_delta"
            })
            .map(|e| e.data["delta"]["partial_json"].as_str().unwrap().to_string())
            .collect()
    }

    #[test]
    fn raw_tool_input_fragments_stream_before_stop() {
        let mut ctx = refusal_ctx(false);
        let _ = ctx.generate_initial_events();
        let first = ctx.process_kiro_event(&Event::ToolUse(tool_evt(
            "toolu_a", "my_tool", r#"{"pa"#, false,
        )));
        let index = tool_block_index(&first, "toolu_a");
        assert_eq!(streamed_tool_input(&first, &index), vec![r#"{"pa"#]);
        assert!(!has_block_stop(&first, index.clone()));

        let second = ctx.process_kiro_event(&Event::ToolUse(tool_evt(
            "toolu_a", "my_tool", r#"th":"/a"}"#, true,
        )));
        assert_eq!(streamed_tool_input(&second, &index), vec![r#"th":"/a"}"#]);
        assert!(has_block_stop(&second, index));

        let final_events = ctx.generate_final_events();
        assert_eq!(message_delta(&final_events)["stop_reason"], "tool_use");
        assert!(final_events.iter().all(|e| e.event != "error"));
    }

    #[test]
    fn parallel_raw_tool_calls_keep_separate_indices() {
        let mut ctx = refusal_ctx(false);
        let mut events = ctx.generate_initial_events();
        for (id, input, stop) in [
            ("toolu_a", r#"{"x":"#, false),
            ("toolu_b", r#"{"y":"#, false),
            ("toolu_a", "1}", true),
            ("toolu_b", "2}", true),
        ] {
            events.extend(
                ctx.process_kiro_event(&Event::ToolUse(tool_evt(id, "my_tool", input, stop))),
            );
        }
        events.extend(ctx.generate_final_events());
        let a = tool_block_index(&events, "toolu_a");
        let b = tool_block_index(&events, "toolu_b");
        assert_ne!(a, b);
        assert_eq!(streamed_tool_input(&events, &a).concat(), r#"{"x":1}"#);
        assert_eq!(streamed_tool_input(&events, &b).concat(), r#"{"y":2}"#);
        assert!(events.iter().any(|e| e.event == "message_stop"));
    }

    #[test]
    fn raw_tool_with_empty_input_emits_empty_object_on_stop() {
        let mut ctx = refusal_ctx(false);
        let mut events = ctx.generate_initial_events();
        let first = ctx.process_kiro_event(&Event::ToolUse(tool_evt("toolu_e", "noop", "", false)));
        assert!(first.is_empty(), "空分片不应提前打开工具块");
        events.extend(first);
        events.extend(ctx.process_kiro_event(&Event::ToolUse(tool_evt("toolu_e", "noop", "", true))));
        let index = tool_block_index(&events, "toolu_e");
        assert_eq!(streamed_tool_input(&events, &index), vec!["{}"]);
        assert!(has_block_stop(&events, index));
    }

    #[test]
    fn raw_tool_late_name_flushes_held_prefix() {
        let mut ctx = refusal_ctx(false);
        let mut events = ctx.generate_initial_events();
        // 首片没有工具名：先暂存，名字到达后连同前缀一并发出。
        let first =
            ctx.process_kiro_event(&Event::ToolUse(tool_evt("toolu_l", "", r#"{"k":"#, false)));
        assert!(first.is_empty());
        events.extend(ctx.process_kiro_event(&Event::ToolUse(tool_evt(
            "toolu_l", "my_tool", "true}", true,
        ))));
        let index = tool_block_index(&events, "toolu_l");
        assert_eq!(streamed_tool_input(&events, &index).concat(), r#"{"k":true}"#);
        let start = events
            .iter()
            .find(|e| e.event == "content_block_start" && e.data["index"] == index)
            .unwrap();
        assert_eq!(start.data["content_block"]["name"], "my_tool");
    }

    #[test]
    fn raw_tool_long_name_is_restored_while_streaming() {
        let mut map = HashMap::new();
        map.insert("short_abc".to_string(), "a_very_long_client_tool_name".to_string());
        let mut ctx =
            StreamContext::new_with_thinking("m", 1, false, map, std::collections::HashSet::new());
        let _ = ctx.generate_initial_events();
        let events = ctx.process_kiro_event(&Event::ToolUse(tool_evt(
            "toolu_s", "short_abc", r#"{"a":"#, false,
        )));
        let index = tool_block_index(&events, "toolu_s");
        let start = events
            .iter()
            .find(|e| e.event == "content_block_start" && e.data["index"] == index)
            .unwrap();
        assert_eq!(start.data["content_block"]["name"], "a_very_long_client_tool_name");
        assert_eq!(streamed_tool_input(&events, &index), vec![r#"{"a":"#]);
    }

    #[test]
    fn rewritten_builtin_tool_is_still_emitted_once_complete() {
        let mut map = HashMap::new();
        map.insert("fs_write".to_string(), "Write".to_string());
        let mut ctx =
            StreamContext::new_with_thinking("m", 1, false, map, std::collections::HashSet::new());
        let _ = ctx.generate_initial_events();
        let first = ctx.process_kiro_event(&Event::ToolUse(tool_evt(
            "toolu_w", "fs_write", r#"{"path":"/a","#, false,
        )));
        assert!(first.is_empty(), "需要改写的工具必须等参数完整");
        let done = ctx.process_kiro_event(&Event::ToolUse(tool_evt(
            "toolu_w", "fs_write", r#""text":"hi"}"#, true,
        )));
        let index = tool_block_index(&done, "toolu_w");
        let input: serde_json::Value =
            serde_json::from_str(&streamed_tool_input(&done, &index).concat()).unwrap();
        assert_eq!(input, json!({"file_path": "/a", "content": "hi"}));
        assert!(has_block_stop(&done, index));
    }

    #[test]
    fn truncated_streamed_tool_call_ends_with_error_and_keeps_block_open() {
        let mut ctx = refusal_ctx(false);
        let mut events = ctx.generate_initial_events();
        events.extend(ctx.process_kiro_event(&Event::ToolUse(tool_evt(
            "toolu_t", "my_tool", r#"{"path":"/tm"#, false,
        ))));
        events.extend(ctx.generate_final_events());
        let index = tool_block_index(&events, "toolu_t");
        assert!(!has_block_stop(&events, index));
        let last = events.last().unwrap();
        assert_eq!(last.event, "error");
        assert_eq!(last.data["error"]["type"], "upstream_tool_json_error");
        assert!(events.iter().all(|e| e.event != "message_stop" && e.event != "message_delta"));
    }

    #[test]
    fn invalid_streamed_tool_json_ends_with_error_and_keeps_block_open() {
        let mut ctx = refusal_ctx(false);
        let mut events = ctx.generate_initial_events();
        events.extend(ctx.process_kiro_event(&Event::ToolUse(tool_evt(
            "toolu_i", "my_tool", r#"{"a":"#, false,
        ))));
        events.extend(ctx.process_kiro_event(&Event::ToolUse(tool_evt(
            "toolu_i", "my_tool", "not json}", true,
        ))));
        events.extend(ctx.generate_final_events());
        let index = tool_block_index(&events, "toolu_i");
        assert!(!has_block_stop(&events, index));
        assert_eq!(events.last().unwrap().event, "error");
        assert!(ctx.tool_json_error_message().is_some());
    }

    #[test]
    fn streamed_tool_output_tokens_do_not_grow_with_fragment_count() {
        let input = r#"{"content":"the quick brown fox jumps over the lazy dog again and again"}"#;
        let whole = {
            let mut ctx = refusal_ctx(false);
            let _ = ctx.generate_initial_events();
            let _ = ctx.process_kiro_event(&Event::ToolUse(tool_evt("t", "my_tool", input, true)));
            ctx.output_tokens
        };
        let split = {
            let mut ctx = refusal_ctx(false);
            let _ = ctx.generate_initial_events();
            let chars: Vec<char> = input.chars().collect();
            let pieces: Vec<String> = chars.chunks(3).map(|c| c.iter().collect()).collect();
            let last = pieces.len() - 1;
            for (i, piece) in pieces.iter().enumerate() {
                let _ = ctx.process_kiro_event(&Event::ToolUse(tool_evt(
                    "t", "my_tool", piece, i == last,
                )));
            }
            ctx.output_tokens
        };
        assert_eq!(whole, split);
    }

    #[test]
    fn incomplete_tool_call_without_refusal_is_still_an_error() {
        let mut ctx = refusal_ctx(false);
        let mut events = ctx.generate_initial_events();
        events.extend(ctx.process_kiro_event(&Event::ToolUse(tool_evt(
            "toolu_half",
            "my_tool",
            r#"{"path":"/tm"#,
            false,
        ))));
        events.extend(ctx.generate_final_events());

        assert!(ctx.tool_json_error_message().is_some());
        assert!(events.iter().any(|event| event.event == "error"));
    }

    #[test]
    fn interrupted_empty_stream_is_not_relabelled_as_empty_completion() {
        let mut ctx = StreamContext::new_with_thinking(
            "claude-opus-5",
            10,
            false,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let _ = ctx.generate_initial_events();

        let final_events = ctx.generate_interrupted_final_events();

        assert!(!ctx.has_empty_completion_error());
        assert!(
            final_events
                .iter()
                .any(|event| event.event == "message_stop")
        );
    }

    #[test]
    fn context_window_stop_reason_is_not_relabelled_as_empty_completion() {
        let mut ctx = StreamContext::new_with_thinking(
            "claude-opus-5",
            10,
            false,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let _ = ctx.generate_initial_events();
        let _ = ctx.process_kiro_event(&Event::ContextUsage(
            crate::kiro::model::events::ContextUsageEvent {
                context_usage_percentage: 100.0,
            },
        ));

        let final_events = ctx.generate_final_events();

        assert!(!ctx.has_empty_completion_error());
        assert!(final_events.iter().any(|event| {
            event.event == "message_delta"
                && event.data["delta"]["stop_reason"] == "model_context_window_exceeded"
        }));
        assert!(
            final_events
                .iter()
                .any(|event| event.event == "message_stop")
        );
    }

    // ---- ToolJsonAccumulator: 流式半截 / 非法工具调用 JSON ----

    fn tool_evt(
        id: &str,
        name: &str,
        input: &str,
        stop: bool,
    ) -> crate::kiro::model::events::ToolUseEvent {
        crate::kiro::model::events::ToolUseEvent {
            name: name.to_string(),
            tool_use_id: id.to_string(),
            input: input.to_string(),
            stop,
        }
    }

    #[test]
    fn tool_json_accumulator_reassembles_split_fragments() {
        let mut acc = ToolJsonAccumulator::new();
        let map = HashMap::new();
        // 用非内置工具名，专注验证分片重组本身（内置名的双向映射另有专项测试）。
        // JSON 被切成三片（切在 token 中间），只有最后一片带 stop。
        assert!(
            acc.push(&tool_evt("t1", "custom_tool", "{\"pa", false), &map)
                .unwrap()
                .is_none()
        );
        assert!(
            acc.push(&tool_evt("t1", "custom_tool", "th\":\"/a", false), &map)
                .unwrap()
                .is_none()
        );
        let completed = acc
            .push(&tool_evt("t1", "custom_tool", ".txt\"}", true), &map)
            .unwrap()
            .unwrap();
        assert_eq!(completed.id, "t1");
        assert_eq!(completed.name, "custom_tool");
        assert_eq!(completed.input, serde_json::json!({"path": "/a.txt"}));
    }

    #[test]
    fn tool_json_accumulator_empty_input_is_empty_object() {
        let mut acc = ToolJsonAccumulator::new();
        let completed = acc
            .push(&tool_evt("t1", "noop", "", true), &HashMap::new())
            .unwrap()
            .unwrap();
        assert_eq!(completed.input, serde_json::json!({}));
    }

    #[test]
    fn tool_json_accumulator_invalid_json_errors() {
        let mut acc = ToolJsonAccumulator::new();
        let err = acc
            .push(
                &tool_evt("t1", "read_file", "{not json", true),
                &HashMap::new(),
            )
            .unwrap_err();
        assert_eq!(err.error_type(), "upstream_tool_json_error");
        assert!(matches!(err, ToolJsonAccumulatorError::InvalidJson { .. }));
    }

    #[test]
    fn tool_json_accumulator_incomplete_on_missing_stop() {
        let mut acc = ToolJsonAccumulator::new();
        // 只来了半截、从未 stop → finish() 报 IncompleteJson。
        assert!(
            acc.push(
                &tool_evt("t1", "read_file", "{\"path\":\"/a", false),
                &HashMap::new()
            )
            .unwrap()
            .is_none()
        );
        let err = acc.finish().unwrap_err();
        assert!(matches!(
            err,
            ToolJsonAccumulatorError::IncompleteJson { .. }
        ));
        // 已取出残留后再 finish() 应成功。
        assert!(acc.finish().is_ok());
    }

    #[test]
    fn tool_json_accumulator_restores_short_tool_name() {
        let mut acc = ToolJsonAccumulator::new();
        let mut map = HashMap::new();
        map.insert(
            "short_abc123".to_string(),
            "the_original_very_long_tool_name".to_string(),
        );
        let completed = acc
            .push(&tool_evt("t1", "short_abc123", "{}", true), &map)
            .unwrap()
            .unwrap();
        assert_eq!(completed.name, "the_original_very_long_tool_name");
    }

    /// 防回归：统一管道的两个去向（流式 emit_completed_tool_use 与非流式 to_anthropic_block）
    /// 对同一 CompletedToolUse 产出一致的 id / name / input。
    #[test]
    fn emit_and_block_agree_on_shape() {
        let completed = CompletedToolUse {
            id: "toolu_1".to_string(),
            name: "read_file".to_string(),
            input: serde_json::json!({"path": "/a"}),
        };

        // 非流式块
        let block = completed.to_anthropic_block();
        assert_eq!(block["type"], "tool_use");
        assert_eq!(block["id"], "toolu_1");
        assert_eq!(block["name"], "read_file");
        assert_eq!(block["input"], serde_json::json!({"path": "/a"}));

        // 流式发出：start 的 id/name 与块一致；delta 的 partial_json 解析后与块 input 一致。
        let mut ctx = StreamContext::new_with_thinking(
            "m",
            1,
            false,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let events = ctx.emit_completed_tool_use(completed);
        let start = events
            .iter()
            .find(|e| {
                e.event == "content_block_start" && e.data["content_block"]["type"] == "tool_use"
            })
            .expect("应有 tool_use content_block_start");
        assert_eq!(start.data["content_block"]["id"], block["id"]);
        assert_eq!(start.data["content_block"]["name"], block["name"]);
        let delta = events
            .iter()
            .find(|e| e.event == "content_block_delta")
            .expect("应有 input_json_delta");
        let partial = delta.data["delta"]["partial_json"].as_str().unwrap();
        let parsed: serde_json::Value = serde_json::from_str(partial).unwrap();
        assert_eq!(
            parsed, block["input"],
            "流式增量拼出的 input 应与非流式块一致"
        );
        assert!(events.iter().any(|e| e.event == "content_block_stop"));
    }

    // ---- <tool_use> XML 泄漏过滤 ----

    #[test]
    fn tool_use_xml_filter_strips_single_chunk_block() {
        let mut f = ToolUseXmlLeakFilter::default();
        let out = f
            .filter("before <tool_use id=\"t\" name=\"Write\">{\"path\":\"/a\"}</tool_use> after")
            + &f.finish();
        assert!(!out.contains("<tool_use"));
        assert!(out.contains("before") && out.contains("after"));
    }

    #[test]
    fn tool_use_xml_filter_strips_cross_chunk_open_split() {
        let mut f = ToolUseXmlLeakFilter::default();
        let mut out = f.filter("before <tool");
        out.push_str(&f.filter("_use id=\"t\">{\"a\":1}</tool_use>after"));
        out.push_str(&f.finish());
        assert!(!out.contains("<tool_use"), "out={out:?}");
        assert!(out.contains("before") && out.contains("after"));
    }

    /// 优化点：闭合标签 `</tool_use>` 被切分到多个 chunk 时也应完整剥离，
    /// 且其后文本不被吞（参考实现在此会漏）。
    #[test]
    fn tool_use_xml_filter_strips_cross_chunk_close_split() {
        let mut f = ToolUseXmlLeakFilter::default();
        let mut out = f.filter("x <tool_use name=\"W\">{\"a\":1}</tool");
        out.push_str(&f.filter("_use>y"));
        out.push_str(&f.finish());
        assert!(!out.contains("<tool_use"), "out={out:?}");
        assert!(
            out.contains('x') && out.contains('y'),
            "闭合跨 chunk 时其后文本不应被吞: {out:?}"
        );
    }

    #[test]
    fn tool_use_xml_filter_keeps_similar_text() {
        let mut f = ToolUseXmlLeakFilter::default();
        let out = f.filter("use <tool_user> here") + &f.finish();
        assert_eq!(out, "use <tool_user> here");
    }

    #[test]
    fn tool_use_xml_filter_drops_unclosed_at_finish() {
        let mut f = ToolUseXmlLeakFilter::default();
        let mut out = f.filter("keep <tool_use name=\"W\">partial...");
        out.push_str(&f.finish());
        assert!(out.contains("keep"));
        assert!(!out.contains("<tool_use") && !out.contains("partial"));
    }

    #[test]
    fn stream_context_filters_tool_use_xml_leak() {
        let mut ctx = StreamContext::new_with_thinking(
            "m",
            1,
            false,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let mut events = ctx.generate_initial_events();
        events.extend(ctx.process_assistant_response("hello <tool"));
        events.extend(ctx.process_assistant_response("_use name=\"W\">{\"a\":1}</tool_use> world"));
        events.extend(ctx.generate_final_events());
        let text: String = events
            .iter()
            .filter(|e| e.event == "content_block_delta" && e.data["delta"]["type"] == "text_delta")
            .filter_map(|e| e.data["delta"]["text"].as_str())
            .collect();
        assert!(!text.contains("<tool_use"), "泄漏未被过滤: {text:?}");
        assert!(text.contains("hello") && text.contains("world"));
    }

    /// 测试用的「已知工具表」：包含 invoke 测试里会合成的工具名，
    /// 让 🅳 工具表校验放行这些名字，从而能验证捞回逻辑本身。
    fn test_known_tools() -> std::collections::HashSet<String> {
        [
            "exec_command",
            "apply_patch",
            "tool_a",
            "tool_b",
            "write_file",
            "wait_agent",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    }

    // ---- extract_invoke_content_blocks: one-shot (non-streaming) reclamation ----

    #[test]
    fn extract_blocks_reclaims_clean_leak_and_strips_stray_token() {
        let text = "call\n<invoke name=\"exec_command\">\n<parameter name=\"cmd\">echo hi</parameter>\n</invoke>";
        let blocks = extract_invoke_content_blocks(
            text,
            &test_known_tools(),
            &std::collections::HashMap::new(),
        );
        let tu = blocks
            .iter()
            .find(|b| b["type"] == "tool_use")
            .expect("must reclaim tool_use");
        assert_eq!(tu["name"], "exec_command");
        assert_eq!(tu["input"]["cmd"], "echo hi");
        assert!(
            !blocks.iter().any(|b| b["type"] == "text"
                && b["text"]
                    .as_str()
                    .map(|t| t.contains("<invoke"))
                    .unwrap_or(false)),
            "no literal <invoke> may remain as text"
        );
        assert!(
            !blocks
                .iter()
                .any(|b| b["type"] == "text" && b["text"] == "call\n"),
            "stray token line must be stripped"
        );
    }

    #[test]
    fn extract_blocks_restores_shortened_name_via_map() {
        let short = "shrunk_name_abcd1234";
        let original = "an_extremely_long_original_tool_name_that_exceeds_the_limit";
        let text = format!(
            "call\n<invoke name=\"{}\">\n<parameter name=\"x\">y</parameter>\n</invoke>",
            short
        );
        let mut known = std::collections::HashSet::new();
        known.insert(short.to_string());
        let mut map = std::collections::HashMap::new();
        map.insert(short.to_string(), original.to_string());
        let blocks = extract_invoke_content_blocks(&text, &known, &map);
        let tu = blocks
            .iter()
            .find(|b| b["type"] == "tool_use")
            .expect("reclaimed");
        assert_eq!(
            tu["name"], original,
            "shortened name must be restored to original"
        );
    }

    #[test]
    fn extract_blocks_does_not_reclaim_fenced_or_unknown() {
        // fenced -> display, not reclaimed
        let fenced = "see:\n```\n<invoke name=\"exec_command\">\n<parameter name=\"cmd\">rm -rf /</parameter>\n</invoke>\n```";
        let b1 = extract_invoke_content_blocks(
            fenced,
            &test_known_tools(),
            &std::collections::HashMap::new(),
        );
        assert!(
            !b1.iter().any(|b| b["type"] == "tool_use"),
            "fenced must not reclaim"
        );
        // unknown tool name -> not reclaimed
        let unknown = "call\n<invoke name=\"not_a_real_tool\">\n<parameter name=\"x\">y</parameter>\n</invoke>";
        let b2 = extract_invoke_content_blocks(
            unknown,
            &test_known_tools(),
            &std::collections::HashMap::new(),
        );
        assert!(
            !b2.iter().any(|b| b["type"] == "tool_use"),
            "unknown name must not reclaim"
        );
    }

    #[test]
    fn extract_blocks_clean_text_is_single_unchanged_text_block() {
        let blocks = extract_invoke_content_blocks(
            "just a normal answer with no tool calls",
            &test_known_tools(),
            &std::collections::HashMap::new(),
        );
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0]["type"], "text");
        assert_eq!(blocks[0]["text"], "just a normal answer with no tool calls");
    }

    #[test]
    fn test_sse_event_format() {
        let event = SseEvent::new("message_start", json!({"type": "message_start"}));
        let sse_str = event.to_sse_string();

        assert!(sse_str.starts_with("event: message_start\n"));
        assert!(sse_str.contains("data: "));
        assert!(sse_str.ends_with("\n\n"));
    }

    #[test]
    fn test_sse_state_manager_message_start() {
        let mut manager = SseStateManager::new();

        // 第一次应该成功
        let event = manager.handle_message_start(json!({"type": "message_start"}));
        assert!(event.is_some());

        // 第二次应该被跳过
        let event = manager.handle_message_start(json!({"type": "message_start"}));
        assert!(event.is_none());
    }

    #[test]
    fn test_sse_state_manager_block_lifecycle() {
        let mut manager = SseStateManager::new();

        // 创建块
        let events = manager.handle_content_block_start(0, "text", json!({}));
        assert_eq!(events.len(), 1);

        // delta
        let event = manager.handle_content_block_delta(0, json!({}));
        assert!(event.is_some());

        // stop
        let event = manager.handle_content_block_stop(0);
        assert!(event.is_some());

        // 重复 stop 应该被跳过
        let event = manager.handle_content_block_stop(0);
        assert!(event.is_none());
    }

    #[test]
    fn test_tool_name_reverse_mapping_in_stream() {
        use crate::kiro::model::events::ToolUseEvent;

        let mut map = HashMap::new();
        map.insert(
            "short_abc12345".to_string(),
            "mcp__very_long_original_tool_name".to_string(),
        );

        let mut ctx =
            StreamContext::new_with_thinking("test-model", 1, false, map, test_known_tools());
        let _ = ctx.generate_initial_events();

        // 模拟 Kiro 返回短名称的 tool_use
        let tool_event = Event::ToolUse(ToolUseEvent {
            name: "short_abc12345".to_string(),
            tool_use_id: "toolu_01".to_string(),
            input: r#"{"key":"value"}"#.to_string(),
            stop: true,
        });

        let events = ctx.process_kiro_event(&tool_event);

        // content_block_start 中的 name 应该是原始长名称
        let start_event = events
            .iter()
            .find(|e| e.event == "content_block_start")
            .unwrap();
        assert_eq!(
            start_event.data["content_block"]["name"], "mcp__very_long_original_tool_name",
            "应还原为原始工具名称"
        );
    }

    #[test]
    fn test_text_delta_after_tool_use_restarts_text_block() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );

        let initial_events = ctx.generate_initial_events();
        assert!(
            initial_events
                .iter()
                .any(|e| e.event == "content_block_start"
                    && e.data["content_block"]["type"] == "text")
        );

        let initial_text_index = ctx
            .text_block_index
            .expect("initial text block index should exist");

        // tool_use 开始会自动关闭现有 text block
        let tool_events = ctx.process_tool_use(&crate::kiro::model::events::ToolUseEvent {
            name: "test_tool".to_string(),
            tool_use_id: "tool_1".to_string(),
            input: "{}".to_string(),
            stop: true, // 累积器仅在 stop=true 时整体发出工具调用（含关闭前一个块）
        });
        assert!(
            tool_events.iter().any(|e| {
                e.event == "content_block_stop"
                    && e.data["index"].as_i64() == Some(initial_text_index as i64)
            }),
            "tool_use should stop the previous text block"
        );

        // 之后再来文本增量，应自动创建新的 text block 而不是往已 stop 的块里写 delta
        let text_events = ctx.process_assistant_response("hello");
        let new_text_start_index = text_events.iter().find_map(|e| {
            if e.event == "content_block_start" && e.data["content_block"]["type"] == "text" {
                e.data["index"].as_i64()
            } else {
                None
            }
        });
        assert!(
            new_text_start_index.is_some(),
            "should start a new text block"
        );
        assert_ne!(
            new_text_start_index.unwrap(),
            initial_text_index as i64,
            "new text block index should differ from the stopped one"
        );
        assert!(
            text_events.iter().any(|e| {
                e.event == "content_block_delta"
                    && e.data["delta"]["type"] == "text_delta"
                    && e.data["delta"]["text"] == "hello"
            }),
            "should emit text_delta after restarting text block"
        );
    }

    #[test]
    fn test_tool_use_flushes_pending_thinking_buffer_text_before_tool_block() {
        // thinking 模式下，短文本可能被暂存在 thinking_buffer 以等待 `<thinking>` 的跨 chunk 匹配。
        // 当紧接着出现 tool_use 时，应先 flush 这段文本，再开始 tool_use block。
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _initial_events = ctx.generate_initial_events();

        // 两段短文本（各 2 个中文字符），总长度仍可能不足以满足 safe_len>0 的输出条件，
        // 因而会留在 thinking_buffer 中等待后续 chunk。
        let ev1 = ctx.process_assistant_response("有修");
        assert!(
            ev1.iter().all(|e| e.event != "content_block_delta"),
            "short prefix should be buffered under thinking mode"
        );
        let ev2 = ctx.process_assistant_response("改：");
        assert!(
            ev2.iter().all(|e| e.event != "content_block_delta"),
            "short prefix should still be buffered under thinking mode"
        );

        let events = ctx.process_tool_use(&crate::kiro::model::events::ToolUseEvent {
            name: "Write".to_string(),
            tool_use_id: "tool_1".to_string(),
            input: "{}".to_string(),
            stop: true, // 累积器仅在 stop=true 时整体发出工具调用（含关闭前一个块）
        });

        let text_start_index = events.iter().find_map(|e| {
            if e.event == "content_block_start" && e.data["content_block"]["type"] == "text" {
                e.data["index"].as_i64()
            } else {
                None
            }
        });
        let pos_text_delta = events.iter().position(|e| {
            e.event == "content_block_delta" && e.data["delta"]["type"] == "text_delta"
        });
        let pos_text_stop = text_start_index.and_then(|idx| {
            events.iter().position(|e| {
                e.event == "content_block_stop" && e.data["index"].as_i64() == Some(idx)
            })
        });
        let pos_tool_start = events.iter().position(|e| {
            e.event == "content_block_start" && e.data["content_block"]["type"] == "tool_use"
        });

        assert!(
            text_start_index.is_some(),
            "should start a text block to flush buffered text"
        );
        assert!(
            pos_text_delta.is_some(),
            "should flush buffered text as text_delta"
        );
        assert!(
            pos_text_stop.is_some(),
            "should stop text block before tool_use block starts"
        );
        assert!(pos_tool_start.is_some(), "should start tool_use block");

        let pos_text_delta = pos_text_delta.unwrap();
        let pos_text_stop = pos_text_stop.unwrap();
        let pos_tool_start = pos_tool_start.unwrap();

        assert!(
            pos_text_delta < pos_text_stop && pos_text_stop < pos_tool_start,
            "ordering should be: text_delta -> text_stop -> tool_use_start"
        );

        assert!(
            events.iter().any(|e| {
                e.event == "content_block_delta"
                    && e.data["delta"]["type"] == "text_delta"
                    && e.data["delta"]["text"] == "有修改："
            }),
            "flushed text should equal the buffered prefix"
        );
    }

    #[test]
    fn test_estimate_tokens() {
        assert!(estimate_tokens("Hello") > 0);
        assert!(estimate_tokens("你好") > 0);
        assert!(estimate_tokens("Hello 你好") > 0);
    }

    #[test]
    fn output_tokens_do_not_depend_on_stream_chunk_boundaries() {
        let make = || {
            StreamContext::new_with_thinking(
                "test-model",
                1,
                false,
                HashMap::new(),
                std::collections::HashSet::new(),
            )
        };
        let mut whole = make();
        whole.process_assistant_response("hello world from kiro");

        let mut chunked = make();
        chunked.process_assistant_response("hello ");
        chunked.process_assistant_response("world ");
        chunked.process_assistant_response("from kiro");

        assert_eq!(whole.output_tokens, chunked.output_tokens);
    }

    #[test]
    fn test_find_real_thinking_start_tag_basic() {
        // 基本情况：正常的开始标签
        assert_eq!(find_real_thinking_start_tag("<thinking>"), Some(0));
        assert_eq!(find_real_thinking_start_tag("prefix<thinking>"), Some(6));
    }

    #[test]
    fn test_find_real_thinking_start_tag_with_backticks() {
        // 被反引号包裹的应该被跳过
        assert_eq!(find_real_thinking_start_tag("`<thinking>`"), None);
        assert_eq!(find_real_thinking_start_tag("use `<thinking>` tag"), None);

        // 先有被包裹的，后有真正的开始标签
        assert_eq!(
            find_real_thinking_start_tag("about `<thinking>` tag<thinking>content"),
            Some(22)
        );
    }

    #[test]
    fn test_find_real_thinking_start_tag_with_quotes() {
        // 被双引号包裹的应该被跳过
        assert_eq!(find_real_thinking_start_tag("\"<thinking>\""), None);
        assert_eq!(find_real_thinking_start_tag("the \"<thinking>\" tag"), None);

        // 被单引号包裹的应该被跳过
        assert_eq!(find_real_thinking_start_tag("'<thinking>'"), None);

        // 混合情况
        assert_eq!(
            find_real_thinking_start_tag("about \"<thinking>\" and '<thinking>' then<thinking>"),
            Some(40)
        );
    }

    #[test]
    fn test_find_real_thinking_end_tag_basic() {
        // 基本情况：正常的结束标签后面有双换行符
        assert_eq!(find_real_thinking_end_tag("</thinking>\n\n"), Some(0));
        assert_eq!(
            find_real_thinking_end_tag("content</thinking>\n\n"),
            Some(7)
        );
        assert_eq!(
            find_real_thinking_end_tag("some text</thinking>\n\nmore text"),
            Some(9)
        );

        // 没有双换行符的情况
        assert_eq!(find_real_thinking_end_tag("</thinking>"), None);
        assert_eq!(find_real_thinking_end_tag("</thinking>\n"), None);
        assert_eq!(find_real_thinking_end_tag("</thinking> more"), None);
    }

    #[test]
    fn test_find_real_thinking_end_tag_with_backticks() {
        // 被反引号包裹的应该被跳过
        assert_eq!(find_real_thinking_end_tag("`</thinking>`\n\n"), None);
        assert_eq!(
            find_real_thinking_end_tag("mention `</thinking>` in code\n\n"),
            None
        );

        // 只有前面有反引号
        assert_eq!(find_real_thinking_end_tag("`</thinking>\n\n"), None);

        // 只有后面有反引号
        assert_eq!(find_real_thinking_end_tag("</thinking>`\n\n"), None);
    }

    #[test]
    fn test_find_real_thinking_end_tag_with_quotes() {
        // 被双引号包裹的应该被跳过
        assert_eq!(find_real_thinking_end_tag("\"</thinking>\"\n\n"), None);
        assert_eq!(
            find_real_thinking_end_tag("the string \"</thinking>\" is a tag\n\n"),
            None
        );

        // 被单引号包裹的应该被跳过
        assert_eq!(find_real_thinking_end_tag("'</thinking>'\n\n"), None);
        assert_eq!(
            find_real_thinking_end_tag("use '</thinking>' as marker\n\n"),
            None
        );

        // 混合情况：双引号包裹后有真正的标签
        assert_eq!(
            find_real_thinking_end_tag("about \"</thinking>\" tag</thinking>\n\n"),
            Some(23)
        );

        // 混合情况：单引号包裹后有真正的标签
        assert_eq!(
            find_real_thinking_end_tag("about '</thinking>' tag</thinking>\n\n"),
            Some(23)
        );
    }

    #[test]
    fn test_non_stream_bare_mention_before_real_boundary_does_not_truncate() {
        // thinking 内部裸提及 `</thinking>` 且其后恰好跟 `\n\n`，真实边界在更后面。
        // 取第一个候选会在提及处截断；取最后一个才能还原完整 thinking 与干净正文。
        let text = "<thinking>I should not emit </thinking>\n\nreal thinking continues</thinking>\n\nanswer";
        let (thinking, remaining) = extract_thinking_from_complete_text(text);

        assert_eq!(
            thinking.as_deref(),
            Some("I should not emit </thinking>\n\nreal thinking continues"),
            "thinking 应完整保留，含内部的裸提及"
        );
        assert_eq!(remaining, "answer", "正文不应残留字面 </thinking>");
        assert!(
            !remaining.contains("</thinking>"),
            "正文不得漏出结束标签: {remaining:?}"
        );
    }

    #[test]
    fn test_find_last_real_thinking_end_tag_picks_final_candidate() {
        // 单个候选：与 find_real_thinking_end_tag 行为一致
        assert_eq!(
            find_last_real_thinking_end_tag("abc</thinking>\n\n"),
            Some(3)
        );
        // 多个候选：取最后一个（"a" + "</thinking>" + "\n\n" + "b" = 15）
        assert_eq!(
            find_last_real_thinking_end_tag("a</thinking>\n\nb</thinking>\n\n"),
            Some(15)
        );
        // 无候选
        assert_eq!(find_last_real_thinking_end_tag("no tag here"), None);
        // 被引号包裹的不算候选
        assert_eq!(find_last_real_thinking_end_tag("`</thinking>`\n\n"), None);
    }

    #[test]
    fn test_find_real_thinking_end_tag_mixed() {
        // 先有被包裹的，后有真正的结束标签
        assert_eq!(
            find_real_thinking_end_tag("discussing `</thinking>` tag</thinking>\n\n"),
            Some(28)
        );

        // 多个被包裹的，最后一个是真正的
        assert_eq!(
            find_real_thinking_end_tag("`</thinking>` and `</thinking>` done</thinking>\n\n"),
            Some(36)
        );

        // 多种引用字符混合
        assert_eq!(
            find_real_thinking_end_tag(
                "`</thinking>` and \"</thinking>\" and '</thinking>' done</thinking>\n\n"
            ),
            Some(54)
        );
    }

    #[test]
    fn test_tool_use_immediately_after_thinking_filters_end_tag_and_closes_thinking_block() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _initial_events = ctx.generate_initial_events();

        let mut all_events = Vec::new();

        // thinking 内容以 `</thinking>` 结尾，但后面没有 `\n\n`（模拟紧跟 tool_use 的场景）
        all_events.extend(ctx.process_assistant_response("<thinking>abc</thinking>"));

        let tool_events = ctx.process_tool_use(&crate::kiro::model::events::ToolUseEvent {
            name: "Write".to_string(),
            tool_use_id: "tool_1".to_string(),
            input: "{}".to_string(),
            stop: true, // 累积器仅在 stop=true 时整体发出工具调用（含关闭前一个块）
        });
        all_events.extend(tool_events);

        all_events.extend(ctx.generate_final_events());

        // 不应把 `</thinking>` 当作 thinking 内容输出
        assert!(
            all_events.iter().all(|e| {
                !(e.event == "content_block_delta"
                    && e.data["delta"]["type"] == "thinking_delta"
                    && e.data["delta"]["thinking"] == "</thinking>")
            }),
            "`</thinking>` should be filtered from output"
        );

        // thinking block 必须在 tool_use block 之前关闭
        let thinking_index = ctx
            .thinking_block_index
            .expect("thinking block index should exist");
        let pos_thinking_stop = all_events.iter().position(|e| {
            e.event == "content_block_stop"
                && e.data["index"].as_i64() == Some(thinking_index as i64)
        });
        let pos_tool_start = all_events.iter().position(|e| {
            e.event == "content_block_start" && e.data["content_block"]["type"] == "tool_use"
        });
        assert!(
            pos_thinking_stop.is_some(),
            "thinking block should be stopped"
        );
        assert!(pos_tool_start.is_some(), "tool_use block should be started");
        assert!(
            pos_thinking_stop.unwrap() < pos_tool_start.unwrap(),
            "thinking block should stop before tool_use block starts"
        );
    }

    #[test]
    fn test_legacy_thinking_block_does_not_fabricate_signature() {
        // 旧的带内 <thinking> 路径没有可验证的上游签名，不得伪造 signature_delta。
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response("<thinking>abc</thinking>\n\nhello"));
        all.extend(ctx.generate_final_events());

        assert!(ctx.thinking_block_index.is_some());
        assert!(!all.iter().any(|e| {
            e.event == "content_block_delta" && e.data["delta"]["type"] == "signature_delta"
        }));
    }

    #[test]
    fn test_final_flush_filters_standalone_thinking_end_tag() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _initial_events = ctx.generate_initial_events();

        let mut all_events = Vec::new();
        all_events.extend(ctx.process_assistant_response("<thinking>abc</thinking>"));
        all_events.extend(ctx.generate_final_events());

        assert!(
            all_events.iter().all(|e| {
                !(e.event == "content_block_delta"
                    && e.data["delta"]["type"] == "thinking_delta"
                    && e.data["delta"]["thinking"] == "</thinking>")
            }),
            "`</thinking>` should be filtered during final flush"
        );
    }

    #[test]
    fn test_thinking_strips_leading_newline_same_chunk() {
        // <thinking>\n 在同一个 chunk 中，\n 应被剥离
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _initial_events = ctx.generate_initial_events();

        let events = ctx.process_assistant_response("<thinking>\nHello world");

        // 找到所有 thinking_delta 事件
        let thinking_deltas: Vec<_> = events
            .iter()
            .filter(|e| {
                e.event == "content_block_delta" && e.data["delta"]["type"] == "thinking_delta"
            })
            .collect();

        // 拼接所有 thinking 内容
        let full_thinking: String = thinking_deltas
            .iter()
            .map(|e| e.data["delta"]["thinking"].as_str().unwrap_or(""))
            .collect();

        assert!(
            !full_thinking.starts_with('\n'),
            "thinking content should not start with \\n, got: {:?}",
            full_thinking
        );
    }

    #[test]
    fn test_thinking_strips_leading_newline_cross_chunk() {
        // <thinking> 在第一个 chunk 末尾，\n 在第二个 chunk 开头
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _initial_events = ctx.generate_initial_events();

        let events1 = ctx.process_assistant_response("<thinking>");
        let events2 = ctx.process_assistant_response("\nHello world");

        let mut all_events = Vec::new();
        all_events.extend(events1);
        all_events.extend(events2);

        let thinking_deltas: Vec<_> = all_events
            .iter()
            .filter(|e| {
                e.event == "content_block_delta" && e.data["delta"]["type"] == "thinking_delta"
            })
            .collect();

        let full_thinking: String = thinking_deltas
            .iter()
            .map(|e| e.data["delta"]["thinking"].as_str().unwrap_or(""))
            .collect();

        assert!(
            !full_thinking.starts_with('\n'),
            "thinking content should not start with \\n across chunks, got: {:?}",
            full_thinking
        );
    }

    #[test]
    fn test_thinking_no_strip_when_no_leading_newline() {
        // <thinking> 后直接跟内容（无 \n），内容应完整保留
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _initial_events = ctx.generate_initial_events();

        let events = ctx.process_assistant_response("<thinking>abc</thinking>\n\ntext");

        let thinking_deltas: Vec<_> = events
            .iter()
            .filter(|e| {
                e.event == "content_block_delta" && e.data["delta"]["type"] == "thinking_delta"
            })
            .collect();

        let full_thinking: String = thinking_deltas
            .iter()
            .filter(|e| {
                !e.data["delta"]["thinking"]
                    .as_str()
                    .unwrap_or("")
                    .is_empty()
            })
            .map(|e| e.data["delta"]["thinking"].as_str().unwrap_or(""))
            .collect();

        assert_eq!(full_thinking, "abc", "thinking content should be 'abc'");
    }

    #[test]
    fn test_text_after_thinking_strips_leading_newlines() {
        // `</thinking>\n\n` 后的文本不应以 \n\n 开头
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _initial_events = ctx.generate_initial_events();

        let events = ctx.process_assistant_response("<thinking>\nabc</thinking>\n\n你好");

        let text_deltas: Vec<_> = events
            .iter()
            .filter(|e| e.event == "content_block_delta" && e.data["delta"]["type"] == "text_delta")
            .collect();

        let full_text: String = text_deltas
            .iter()
            .map(|e| e.data["delta"]["text"].as_str().unwrap_or(""))
            .collect();

        assert!(
            !full_text.starts_with('\n'),
            "text after thinking should not start with \\n, got: {:?}",
            full_text
        );
        assert_eq!(full_text, "你好");
    }

    /// 辅助函数：从事件列表中提取所有 thinking_delta 的拼接内容
    fn collect_thinking_content(events: &[SseEvent]) -> String {
        events
            .iter()
            .filter(|e| {
                e.event == "content_block_delta" && e.data["delta"]["type"] == "thinking_delta"
            })
            .map(|e| e.data["delta"]["thinking"].as_str().unwrap_or(""))
            .filter(|s| !s.is_empty())
            .collect()
    }

    /// 辅助函数：从事件列表中提取所有 text_delta 的拼接内容
    fn collect_text_content(events: &[SseEvent]) -> String {
        events
            .iter()
            .filter(|e| e.event == "content_block_delta" && e.data["delta"]["type"] == "text_delta")
            .map(|e| e.data["delta"]["text"].as_str().unwrap_or(""))
            .collect()
    }

    /// 辅助函数：从事件列表中提取所有合成的 tool_use 调用
    ///
    /// 抓 `content_block_start` 里 `content_block.type == "tool_use"` 的 name，
    /// 再配对同 index 的 `input_json_delta.partial_json`，返回 (name, input_json)。
    fn collect_tool_uses(events: &[SseEvent]) -> Vec<(String, String)> {
        let mut result = Vec::new();
        for e in events.iter() {
            if e.event == "content_block_start" && e.data["content_block"]["type"] == "tool_use" {
                let index = e.data["index"].as_i64();
                let name = e.data["content_block"]["name"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                // 找同 index 的 input_json_delta
                let input = events
                    .iter()
                    .find(|d| {
                        d.event == "content_block_delta"
                            && d.data["index"].as_i64() == index
                            && d.data["delta"]["type"] == "input_json_delta"
                    })
                    .and_then(|d| d.data["delta"]["partial_json"].as_str())
                    .unwrap_or("")
                    .to_string();
                result.push((name, input));
            }
        }
        result
    }

    #[test]
    fn test_invoke_sniff_backtick_wrapped_is_not_captured() {
        // 🔴 防误伤：被反引号包裹的 <invoke> 是引用，不应被抓
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response("示例：`<invoke name=\"x\">` 这种写法"));
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert!(tools.is_empty(), "被反引号包裹的不应被抓: {:?}", tools);

        let text = collect_text_content(&all);
        assert!(
            text.contains("<invoke name=\"x\">"),
            "原文应原样保留在 text 中: {:?}",
            text
        );
    }

    #[test]
    fn test_invoke_sniff_single_bare_invoke() {
        // 🟢 单个裸 invoke（无外壳）
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(
            "<invoke name=\"exec_command\"><parameter name=\"cmd\">ls</parameter></invoke>",
        ));
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert_eq!(tools.len(), 1, "应合成 1 个 tool_use: {:?}", tools);
        assert_eq!(tools[0].0, "exec_command", "name 应为 exec_command");
        let parsed: serde_json::Value =
            serde_json::from_str(&tools[0].1).expect("input 应为合法 JSON");
        assert_eq!(parsed["cmd"], "ls", "input 应含 cmd=ls");
    }

    #[test]
    fn test_invoke_sniff_param_value_with_lt_multiline_chinese() {
        // 🟢 参数值含 `<`、多行、中文 → 不被截断
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let value = "第一行 a < b\n第二行 路径 /tmp/中文";
        let chunk = format!(
            "<invoke name=\"write_file\"><parameter name=\"content\">{}</parameter></invoke>",
            value
        );
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(&chunk));
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert_eq!(tools.len(), 1, "应合成 1 个 tool_use: {:?}", tools);
        let parsed: serde_json::Value =
            serde_json::from_str(&tools[0].1).expect("input 应为合法 JSON");
        assert_eq!(
            parsed["content"], value,
            "参数值应完整保留（含 < / 多行 / 中文）"
        );
    }

    #[test]
    fn test_invoke_sniff_two_invokes_sequential() {
        // 🟢 2 个 invoke 串联 → 2 个 tool_use
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(
            "<invoke name=\"tool_a\"><parameter name=\"x\">1</parameter></invoke><invoke name=\"tool_b\"><parameter name=\"y\">2</parameter></invoke>",
        ));
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert_eq!(tools.len(), 2, "应合成 2 个 tool_use: {:?}", tools);
        assert_eq!(tools[0].0, "tool_a");
        assert_eq!(tools[1].0, "tool_b");
    }

    #[test]
    fn test_invoke_sniff_split_across_chunks() {
        // 🟢 跨 chunk 分片：标签被切碎多次喂入
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response("<inv"));
        all.extend(ctx.process_assistant_response("oke name=\"exec_command\">"));
        all.extend(ctx.process_assistant_response("<parameter name=\"cmd\">ls</parameter></in"));
        all.extend(ctx.process_assistant_response("voke>"));
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert_eq!(tools.len(), 1, "跨 chunk 应合成 1 个 tool_use: {:?}", tools);
        assert_eq!(tools[0].0, "exec_command");
        let parsed: serde_json::Value =
            serde_json::from_str(&tools[0].1).expect("input 应为合法 JSON");
        assert_eq!(parsed["cmd"], "ls");
    }

    #[test]
    fn test_invoke_sniff_strips_stray_call_token() {
        // 🟢 stray token：<invoke> 前有单独一行 `call` → 剥掉，text 不含残留 call
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(
            "call\n<invoke name=\"exec_command\"><parameter name=\"cmd\">ls</parameter></invoke>",
        ));
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert_eq!(tools.len(), 1, "应合成 1 个 tool_use: {:?}", tools);

        let text = collect_text_content(&all);
        assert!(
            !text.contains("call"),
            "前置的 stray `call` 应被剥掉，text 不应残留: {:?}",
            text
        );
    }

    #[test]
    fn strip_trailing_stray_preserves_preceding_newline() {
        // 回归：narrative 文本后跟一行 stray token（`some text\ncall`）。
        // 旧实现把 stray 行连同其【前面的换行】一起剥掉 -> 得到 "some text"（无换行结尾），
        // 这会让随后的 invoke_looks_like_real_leak 行首启发式失败、漏捞真泄漏。
        // 正确：只剥 stray 行本身，保留前一行的换行 -> "some text\n"。
        let got = strip_trailing_stray_tokens("some text\ncall");
        assert_eq!(
            got, "some text\n",
            "must keep the newline terminating the narrative line so the invoke stays line-start"
        );
        // 且剥完的结果应让行首判定通过
        assert!(
            invoke_looks_like_real_leak(got),
            "stripped narrative must still look like a line-start leak (ends with newline)"
        );
    }

    #[test]
    fn test_invoke_sniff_reclaims_after_narrative_then_stray_token() {
        // 端到端：`正文\ncall\n<invoke...>` —— 正文 + stray token + 真泄漏 invoke。
        // 旧实现漏捞（stray 剥过头把正文和 invoke 挤一行），修后应成功捞回 tool_use。
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(
            "先看看结果。\ncall\n<invoke name=\"exec_command\"><parameter name=\"cmd\">ls</parameter></invoke>",
        ));
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert_eq!(
            tools.len(),
            1,
            "narrative+stray+invoke 应捞回 1 个 tool_use: {:?}",
            tools
        );
        let text = collect_text_content(&all);
        assert!(text.contains("先看看结果"), "叙述正文应保留: {:?}", text);
        assert!(
            !text.contains("call\n<invoke") && !text.contains("<invoke"),
            "invoke 不应泄漏为文本: {:?}",
            text
        );
    }

    #[test]
    fn test_invoke_sniff_keeps_narrative_before_invoke() {
        // 🟢 invoke 前有叙述：text 含"先看看"，1 个 tool_use
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(
            "先看看\n<invoke name=\"exec_command\"><parameter name=\"cmd\">ls</parameter></invoke>",
        ));
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert_eq!(tools.len(), 1, "应合成 1 个 tool_use: {:?}", tools);

        let text = collect_text_content(&all);
        assert!(
            text.contains("先看看"),
            "叙述文本应保留在 text 中: {:?}",
            text
        );
    }

    #[test]
    fn test_invoke_sniff_truncated_block_not_captured() {
        // 🔴 截断半块（无 </invoke> 闭合）→ 0 tool_use
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(
            "<invoke name=\"exec_command\"><parameter name=\"cmd\">ls",
        ));
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert!(tools.is_empty(), "未闭合的块不应被抓: {:?}", tools);
    }

    #[test]
    fn test_invoke_midsentence_not_captured() {
        // 🔴 P1：正文里嵌在句子中间（无反引号、非行首）的 <invoke> 是讨论文本，不应被抓
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(
            "解析器示意：模型吐出 <invoke name=\"exec_command\"><parameter name=\"cmd\">ls</parameter></invoke> 这种文本",
        ));
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert!(
            tools.is_empty(),
            "句中讨论的 <invoke> 不应被抓: {:?}",
            tools
        );

        let text = collect_text_content(&all);
        assert!(
            text.contains("解析器示意") && text.contains("这种文本"),
            "正文应完整保留（含前后叙述）: {:?}",
            text
        );
        assert!(
            text.contains("<invoke name=\"exec_command\">"),
            "原 <invoke> 文本应原样保留在 text 中: {:?}",
            text
        );
    }

    #[test]
    fn test_invoke_midsentence_unclosed_not_hold() {
        // 🔴 P2：流式中途遇到句中不闭合的 <invoke，不应 hold 住后续文本到流末尾
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        // 第一次 process：句中不闭合的 <invoke>，前面同一行有正文“讨论”
        let first = ctx.process_assistant_response("讨论 <invoke name=\"x\"> 语义，");
        let first_text = collect_text_content(&first);
        assert!(
            first_text.contains("讨论"),
            "句中不闭合的 <invoke 不应 hold 住正文，应及时吐出“讨论”: {:?}",
            first_text
        );

        let mut all = first;
        all.extend(ctx.process_assistant_response("后面内容。"));
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert!(
            tools.is_empty(),
            "不闭合的句中 <invoke 不应被抓: {:?}",
            tools
        );

        let text = collect_text_content(&all);
        assert!(
            text.contains("讨论") && text.contains("语义") && text.contains("后面内容。"),
            "全部正文应完整保留: {:?}",
            text
        );
    }

    #[test]
    fn test_invoke_multiline_patch_split_still_captured() {
        // 🟢 P3：行首合法 invoke，参数值是 20+ 行多行文本（模拟 apply_patch），
        // 逐行流式喂入。修复前换行数 ≥16 会被 too_long 误杀降级成文本；修复后应抓到。
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        // 构造一个 24 行的多行 patch 内容
        let mut patch_lines = Vec::new();
        for i in 0..24 {
            patch_lines.push(format!("+ line number {i} of the patch body"));
        }
        let patch_value = patch_lines.join("\n");

        // 整块拼好后，按行切片逐片喂入（每片末尾补回换行，最后一行不补）
        let full = format!(
            "<invoke name=\"apply_patch\"><parameter name=\"input\">{}</parameter></invoke>",
            patch_value
        );
        let mut all = Vec::new();
        // 按换行拆成片，逐片喂；保证 invoke 在每片到齐前换行数早已 ≥16
        let bytes = full.as_bytes();
        let mut idx = 0;
        while idx < bytes.len() {
            // 找到下一个换行边界（含换行）作为一片
            let mut end = idx;
            while end < bytes.len() && bytes[end] != b'\n' {
                end += 1;
            }
            if end < bytes.len() {
                end += 1; // 把换行也带上
            }
            let piece = std::str::from_utf8(&bytes[idx..end]).unwrap();
            all.extend(ctx.process_assistant_response(piece));
            idx = end;
        }
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert_eq!(
            tools.len(),
            1,
            "分片喂入的多行 invoke 应抓到 1 个 tool_use: {:?}",
            tools
        );
        assert_eq!(tools[0].0, "apply_patch", "name 应为 apply_patch");
        let parsed: serde_json::Value =
            serde_json::from_str(&tools[0].1).expect("input 应为合法 JSON");
        assert_eq!(
            parsed["input"], patch_value,
            "多行参数值应完整保留（换行不丢）"
        );
    }

    #[test]
    fn test_invoke_large_patch_split_captured() {
        // 🟢 P3：参数值 ~17KB 多行，分片喂入，断言抓到 1 个 tool_use（在 256KB 上限之下）。
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        // 每行 ~70 字节 × 250 行 ≈ 17KB
        let mut lines = Vec::new();
        for i in 0..250 {
            lines.push(format!(
                "+ patch content row {i:04} padding xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
            ));
        }
        let big_value = lines.join("\n");
        assert!(
            big_value.len() > 16 * 1024,
            "测试数据应 >16KB，实际 {}",
            big_value.len()
        );

        let full = format!(
            "<invoke name=\"apply_patch\"><parameter name=\"input\">{}</parameter></invoke>",
            big_value
        );
        // 固定 512 字节一片喂入（注意 UTF-8 边界，这里内容是 ASCII 安全）
        let mut all = Vec::new();
        let bytes = full.as_bytes();
        let mut idx = 0;
        while idx < bytes.len() {
            let end = (idx + 512).min(bytes.len());
            let piece = std::str::from_utf8(&bytes[idx..end]).unwrap();
            all.extend(ctx.process_assistant_response(piece));
            idx = end;
        }
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert_eq!(
            tools.len(),
            1,
            "~17KB 分片喂入的 invoke 应抓到 1 个 tool_use: {:?}",
            tools.iter().map(|t| &t.0).collect::<Vec<_>>()
        );
        assert_eq!(tools[0].0, "apply_patch");
        let parsed: serde_json::Value =
            serde_json::from_str(&tools[0].1).expect("input 应为合法 JSON");
        assert_eq!(parsed["input"], big_value, "大 patch 参数值应完整保留");
    }

    #[test]
    fn test_unclosed_invoke_eventually_flushed_as_text() {
        // 🟢 锁定字节兜底仍在：行首 `<invoke>` 永不闭合、喂入超过 MAX_INVOKE_HOLD_BYTES，
        // 应被当文本吐出（不无限 hold）。
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        // 行首开标签，永不闭合；填充超过上限的纯文本（无 </invoke>）
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response("<invoke name=\"x\">"));
        // 一次喂入超过上限的内容（用不含 `<` 的填充，避免触发其它路径）
        let filler = "A".repeat(StreamContext::MAX_INVOKE_HOLD_BYTES + 1024);
        all.extend(ctx.process_assistant_response(&filler));
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert!(
            tools.is_empty(),
            "永不闭合的 invoke 不应被抓: {:?}",
            tools.len()
        );

        let text = collect_text_content(&all);
        assert!(
            text.contains("<invoke name=\"x\">"),
            "超上限的未闭合块应被当文本吐出（含开标签）"
        );
        assert!(
            text.contains(&"A".repeat(100)),
            "填充文本应被吐出，不应无限 hold"
        );
    }

    #[test]
    fn test_invoke_in_markdown_list_not_captured() {
        // 🔴 markdown 列表项 `- <invoke>` 当讨论文本，不抓。
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(
            "- <invoke name=\"exec_command\"><parameter name=\"cmd\">rm -rf /</parameter></invoke>",
        ));
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert!(
            tools.is_empty(),
            "markdown 列表里的 <invoke> 不应被抓: {:?}",
            tools
        );
        let text = collect_text_content(&all);
        assert!(
            text.contains("rm -rf /"),
            "危险命令应留在文本里、不被执行: {:?}",
            text
        );
    }

    #[test]
    fn test_invoke_in_blockquote_not_captured() {
        // 🔴 引用 `> <invoke>` 当讨论文本，不抓。
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(
            "> <invoke name=\"exec_command\"><parameter name=\"cmd\">rm -rf /</parameter></invoke>",
        ));
        all.extend(ctx.generate_final_events());

        let tools = collect_tool_uses(&all);
        assert!(
            tools.is_empty(),
            "引用块里的 <invoke> 不应被抓: {:?}",
            tools
        );
        let text = collect_text_content(&all);
        assert!(
            text.contains("rm -rf /"),
            "危险命令应留在文本里、不被执行: {:?}",
            text
        );
    }

    fn block_start_position(events: &[SseEvent], block_type: &str) -> (usize, i64) {
        let pos = events
            .iter()
            .position(|e| {
                e.event == "content_block_start" && e.data["content_block"]["type"] == block_type
            })
            .unwrap_or_else(|| panic!("{block_type} block should start"));
        let idx = events[pos].data["index"]
            .as_i64()
            .unwrap_or_else(|| panic!("{block_type} block index should exist"));
        (pos, idx)
    }

    fn block_stop_position(events: &[SseEvent], index: i64) -> usize {
        events
            .iter()
            .position(|e| {
                e.event == "content_block_stop" && e.data["index"].as_i64() == Some(index)
            })
            .unwrap_or_else(|| panic!("block {index} should stop"))
    }

    #[test]
    fn test_end_tag_newlines_split_across_events() {
        // `</thinking>\n` 在 chunk 1，`\n` 在 chunk 2，`text` 在 chunk 3
        // 确保 `</thinking>` 不会被部分当作 thinking 内容发出
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _initial_events = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response("<thinking>\nabc</thinking>\n"));
        all.extend(ctx.process_assistant_response("\n"));
        all.extend(ctx.process_assistant_response("你好"));
        all.extend(ctx.generate_final_events());

        let thinking = collect_thinking_content(&all);
        assert_eq!(
            thinking, "abc",
            "thinking should be 'abc', got: {:?}",
            thinking
        );

        let text = collect_text_content(&all);
        assert_eq!(text, "你好", "text should be '你好', got: {:?}", text);
    }

    #[test]
    fn test_end_tag_alone_in_chunk_then_newlines_in_next() {
        // `</thinking>` 单独在一个 chunk，`\n\ntext` 在下一个 chunk
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _initial_events = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response("<thinking>\nabc</thinking>"));
        all.extend(ctx.process_assistant_response("\n\n你好"));
        all.extend(ctx.generate_final_events());

        let thinking = collect_thinking_content(&all);
        assert_eq!(
            thinking, "abc",
            "thinking should be 'abc', got: {:?}",
            thinking
        );

        let text = collect_text_content(&all);
        assert_eq!(text, "你好", "text should be '你好', got: {:?}", text);
    }

    #[test]
    fn test_start_tag_newline_split_across_events() {
        // `\n\n` 在 chunk 1，`<thinking>` 在 chunk 2，`\n` 在 chunk 3
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _initial_events = ctx.generate_initial_events();

        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response("\n\n"));
        all.extend(ctx.process_assistant_response("<thinking>"));
        all.extend(ctx.process_assistant_response("\n"));
        all.extend(ctx.process_assistant_response("abc</thinking>\n\ntext"));
        all.extend(ctx.generate_final_events());

        let thinking = collect_thinking_content(&all);
        assert_eq!(
            thinking, "abc",
            "thinking should be 'abc', got: {:?}",
            thinking
        );

        let text = collect_text_content(&all);
        assert_eq!(text, "text", "text should be 'text', got: {:?}", text);
    }

    #[test]
    fn test_full_flow_maximally_split() {
        // 极端拆分：每个关键边界都在不同 chunk
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _initial_events = ctx.generate_initial_events();

        let mut all = Vec::new();
        // \n\n<thinking>\n 拆成多段
        all.extend(ctx.process_assistant_response("\n"));
        all.extend(ctx.process_assistant_response("\n"));
        all.extend(ctx.process_assistant_response("<thin"));
        all.extend(ctx.process_assistant_response("king>"));
        all.extend(ctx.process_assistant_response("\n"));
        all.extend(ctx.process_assistant_response("hello"));
        // </thinking>\n\n 拆成多段
        all.extend(ctx.process_assistant_response("</thi"));
        all.extend(ctx.process_assistant_response("nking>"));
        all.extend(ctx.process_assistant_response("\n"));
        all.extend(ctx.process_assistant_response("\n"));
        all.extend(ctx.process_assistant_response("world"));
        all.extend(ctx.generate_final_events());

        let thinking = collect_thinking_content(&all);
        assert_eq!(
            thinking, "hello",
            "thinking should be 'hello', got: {:?}",
            thinking
        );

        let text = collect_text_content(&all);
        assert_eq!(text, "world", "text should be 'world', got: {:?}", text);
    }

    #[test]
    fn test_thinking_only_ends_turn_without_padding() {
        // 只有 thinking、上游没有截断信号：按 end_turn 正常结束，不补空格正文。
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let mut all = ctx.generate_initial_events();
        all.extend(ctx.process_assistant_response("<thinking>\nabc</thinking>"));
        all.extend(ctx.generate_final_events());

        let delta = all
            .iter()
            .find(|e| e.event == "message_delta")
            .expect("should have message_delta event");
        assert_eq!(delta.data["delta"]["stop_reason"], "end_turn");
        assert!(
            !all.iter().any(|e| {
                e.event == "content_block_start" && e.data["content_block"]["type"] == "text"
            }),
            "thinking-only turn must not get a padding text block"
        );
        assert_eq!(collect_thinking_content(&all).trim(), "abc");
    }

    #[test]
    fn native_stop_reason_max_tokens_is_honored_for_thinking_only() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let mut all = ctx.generate_initial_events();
        all.extend(ctx.process_assistant_response("<thinking>\nabc</thinking>"));
        let metadata = crate::kiro::model::events::MetadataEvent {
            stop_reason: Some("MAX_TOKENS".to_string()),
            ..Default::default()
        };
        all.extend(ctx.process_kiro_event(&Event::Metadata(metadata)));
        all.extend(ctx.generate_final_events());
        let delta = all.iter().find(|e| e.event == "message_delta").unwrap();
        assert_eq!(delta.data["delta"]["stop_reason"], "max_tokens");
    }

    #[test]
    fn native_stop_sequence_is_mapped() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let mut all = ctx.generate_initial_events();
        all.extend(ctx.process_assistant_response("hello"));
        let metadata = crate::kiro::model::events::MetadataEvent {
            stop_reason: Some("STOP_SEQUENCE".to_string()),
            ..Default::default()
        };
        all.extend(ctx.process_kiro_event(&Event::Metadata(metadata)));
        all.extend(ctx.generate_final_events());
        let delta = all.iter().find(|e| e.event == "message_delta").unwrap();
        assert_eq!(delta.data["delta"]["stop_reason"], "stop_sequence");
    }

    #[test]
    fn test_thinking_with_text_keeps_end_turn_stop_reason() {
        // thinking + text 的情况，stop_reason 应为 end_turn
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _initial_events = ctx.generate_initial_events();

        let mut all_events = Vec::new();
        all_events.extend(ctx.process_assistant_response("<thinking>\nabc</thinking>\n\nHello"));
        all_events.extend(ctx.generate_final_events());

        let message_delta = all_events
            .iter()
            .find(|e| e.event == "message_delta")
            .expect("should have message_delta event");

        assert_eq!(
            message_delta.data["delta"]["stop_reason"], "end_turn",
            "stop_reason should be end_turn when text is also produced"
        );
    }

    #[test]
    fn test_thinking_with_tool_use_keeps_tool_use_stop_reason() {
        // thinking + tool_use 的情况，stop_reason 应为 tool_use
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _initial_events = ctx.generate_initial_events();

        let mut all_events = Vec::new();
        all_events.extend(ctx.process_assistant_response("<thinking>\nabc</thinking>"));
        all_events.extend(
            ctx.process_tool_use(&crate::kiro::model::events::ToolUseEvent {
                name: "test_tool".to_string(),
                tool_use_id: "tool_1".to_string(),
                input: "{}".to_string(),
                stop: true,
            }),
        );
        all_events.extend(ctx.generate_final_events());

        let message_delta = all_events
            .iter()
            .find(|e| e.event == "message_delta")
            .expect("should have message_delta event");

        assert_eq!(
            message_delta.data["delta"]["stop_reason"], "tool_use",
            "stop_reason should be tool_use when tool_use is present"
        );
    }

    // ===== 新增回归测试：P0-1 参数含字面 XML / 🅱 代码围栏 / 🅳 工具表 / 🅲 card =====

    /// 🅿️ P0-1：参数值里含字面 `</invoke>`，块不应被假闭合截断，input 要完整。
    #[test]
    fn test_invoke_param_value_contains_literal_invoke_close() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();
        // patch 正文里出现字面 </invoke>，真正的闭合在最后
        let payload = "count\n<invoke name=\"apply_patch\"><parameter name=\"input\">line1\n</invoke>\nstill in patch\nline3</parameter></invoke>";
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(payload));
        all.extend(ctx.generate_final_events());
        let tools = collect_tool_uses(&all);
        assert_eq!(tools.len(), 1, "应合成 1 个 tool_use: {:?}", tools);
        assert_eq!(tools[0].0, "apply_patch");
        let parsed: serde_json::Value = serde_json::from_str(&tools[0].1).expect("合法 JSON");
        let input = parsed["input"].as_str().expect("有 input");
        assert!(
            input.contains("still in patch"),
            "input 不应被假闭合截断: {input:?}"
        );
        assert!(input.contains("line3"), "input 应含 line3: {input:?}");
        let text = collect_text_content(&all);
        assert!(
            !text.contains("still in patch"),
            "patch 正文不应泄漏到 text: {text:?}"
        );
    }

    /// 🅿️ P0-1：参数值里含字面 `</parameter>`，值不应被截断丢失后半段。
    #[test]
    fn test_invoke_param_value_contains_literal_parameter_close() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();
        let payload = "count\n<invoke name=\"apply_patch\"><parameter name=\"input\">before</parameter> after the fake close</parameter></invoke>";
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(payload));
        all.extend(ctx.generate_final_events());
        let tools = collect_tool_uses(&all);
        assert_eq!(tools.len(), 1, "应合成 1 个 tool_use: {:?}", tools);
        let parsed: serde_json::Value = serde_json::from_str(&tools[0].1).expect("合法 JSON");
        let input = parsed["input"].as_str().expect("有 input");
        assert!(
            input.contains("after the fake close"),
            "后半段不应丢: {input:?}"
        );
    }

    /// 🅱：代码围栏（```）内的 <invoke> 是正文展示，不应被捞回成 tool_use。
    #[test]
    fn test_invoke_inside_code_fence_not_captured() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();
        let payload = "示例代码：\n```\n<invoke name=\"exec_command\"><parameter name=\"cmd\">rm -rf /</parameter></invoke>\n```\n讲解完毕。";
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(payload));
        all.extend(ctx.generate_final_events());
        let tools = collect_tool_uses(&all);
        assert!(tools.is_empty(), "围栏内展示文本不应被捞回: {:?}", tools);
        let text = collect_text_content(&all);
        assert!(
            text.contains("<invoke name=\"exec_command\">"),
            "应原样保留: {text:?}"
        );
    }

    /// 🅳：合成出的工具名不在已知工具表里 → 不捞回，当文本吐出（防误执行）。
    #[test]
    fn test_invoke_unknown_tool_name_not_synthesized() {
        // 已知工具表里没有 totally_unknown_tool
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();
        let payload = "count\n<invoke name=\"totally_unknown_tool\"><parameter name=\"x\">1</parameter></invoke>";
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(payload));
        all.extend(ctx.generate_final_events());
        let tools = collect_tool_uses(&all);
        assert!(tools.is_empty(), "未知工具名不应被合成: {:?}", tools);
        let text = collect_text_content(&all);
        assert!(
            text.contains("totally_unknown_tool"),
            "未知工具应原样当文本: {text:?}"
        );
    }

    /// 🅳：已知工具表为空（请求没带 tools）→ 一律不捞回，宁可漏捞不可误执行。
    #[test]
    fn test_invoke_empty_known_tools_never_captured() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let _ = ctx.generate_initial_events();
        let payload =
            "count\n<invoke name=\"exec_command\"><parameter name=\"cmd\">ls</parameter></invoke>";
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(payload));
        all.extend(ctx.generate_final_events());
        let tools = collect_tool_uses(&all);
        assert!(tools.is_empty(), "工具表为空时不应捞回: {:?}", tools);
    }

    /// 🅲：stray token `card` 也应被剥掉，块仍被捞回。
    #[test]
    fn test_invoke_strips_stray_card_token() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();
        let payload = "我先等结果。\n\ncard\n<invoke name=\"wait_agent\"><parameter name=\"x\">1</parameter></invoke>";
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(payload));
        all.extend(ctx.generate_final_events());
        let tools = collect_tool_uses(&all);
        assert_eq!(tools.len(), 1, "card 前缀的块应被捞回: {:?}", tools);
        assert_eq!(tools[0].0, "wait_agent");
        let text = collect_text_content(&all);
        assert!(
            !text.contains("card"),
            "card stray token 不应泄漏: {text:?}"
        );
        assert!(text.contains("我先等结果"), "正常叙述应保留: {text:?}");
    }

    /// 🅱 跨 chunk：``` 围栏开标签在 chunk 边界被切碎，仍能正确识别围栏内不捞回。
    #[test]
    fn test_invoke_fence_split_across_chunks() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();
        let mut all = Vec::new();
        // 围栏开标签分两个 chunk 到达
        all.extend(ctx.process_assistant_response("看代码：\n``"));
        all.extend(ctx.process_assistant_response(
            "`\n<invoke name=\"exec_command\"><parameter name=\"cmd\">x</parameter></invoke>\n```",
        ));
        all.extend(ctx.generate_final_events());
        let tools = collect_tool_uses(&all);
        assert!(tools.is_empty(), "跨 chunk 围栏内不应捞回: {:?}", tools);
    }

    /// 🟡 回归（Reviewer 问题1）：连发 burst，块 A 在 `</invoke>` 前混了非 `>` 收尾文字，
    /// 不应把 A、B 误合并成一个块、也不应让 B 的参数串进 A。两个块都应独立捞回。
    #[test]
    fn test_invoke_burst_with_trailing_text_not_merged() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();
        let payload = "count\n<invoke name=\"tool_a\"><parameter name=\"x\">1</parameter>trailing plain</invoke><invoke name=\"tool_b\"><parameter name=\"y\">2</parameter></invoke>";
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(payload));
        all.extend(ctx.generate_final_events());
        let tools = collect_tool_uses(&all);
        assert_eq!(
            tools.len(),
            2,
            "应独立合成 2 个 tool_use，不能误合并: {:?}",
            tools
        );
        assert_eq!(tools[0].0, "tool_a");
        assert_eq!(tools[1].0, "tool_b");
        let a: serde_json::Value = serde_json::from_str(&tools[0].1).expect("合法 JSON");
        let b: serde_json::Value = serde_json::from_str(&tools[1].1).expect("合法 JSON");
        assert!(a.get("y").is_none(), "B 的参数 y 不应串进 A: {a:?}");
        assert_eq!(a["x"], "1");
        assert_eq!(b["y"], "2");
    }

    /// 🟢 正常连发 burst（块紧贴、A 以 </parameter> 收尾）仍应正确拆成两个。
    #[test]
    fn test_invoke_burst_clean_two_blocks() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();
        let payload = "count\n<invoke name=\"tool_a\"><parameter name=\"x\">1</parameter></invoke><invoke name=\"tool_b\"><parameter name=\"y\">2</parameter></invoke>";
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(payload));
        all.extend(ctx.generate_final_events());
        let tools = collect_tool_uses(&all);
        assert_eq!(tools.len(), 2, "紧贴连发应拆成 2 个: {:?}", tools);
        assert_eq!(tools[0].0, "tool_a");
        assert_eq!(tools[1].0, "tool_b");
    }

    /// 🔁 回放验证：用问题 thread `019e9e8d` 里真实的 `count\n<invoke>` 泄漏原文，
    /// 断言新容错把它捞回成结构化 tool_use（而不是泄漏成字面 XML 文本）。
    /// 真实工具名 exec_command 在工具表里 → 应捞回；参数 cmd / yield_time_ms 完整。
    #[test]
    fn test_invoke_real_leak_sample_from_thread_019e9e8d() {
        let known: std::collections::HashSet<String> =
            ["exec_command", "update_plan", "update_goal"]
                .iter()
                .map(|s| s.to_string())
                .collect();
        let mut ctx =
            StreamContext::new_with_thinking("test-model", 1, false, HashMap::new(), known);
        let _ = ctx.generate_initial_events();
        // 逐字摘自 thread 019e9e8d 真实泄漏 assistant 消息
        let real = "）。\n\ncount\n<invoke name=\"exec_command\">\n<parameter name=\"cmd\">cd /Users/yuyifeng/.codex/everything-codex/runtime/agent-tools && python3 -m pytest -q -p no:cacheprovider objects/dev/beads/leaves/create_issue/ 2>&1 | tail -8</parameter>\n<parameter name=\"yield_time_ms\">60000</parameter>\n</invoke>";
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(real));
        all.extend(ctx.generate_final_events());
        let tools = collect_tool_uses(&all);
        assert_eq!(
            tools.len(),
            1,
            "真实泄漏样本应被捞回成 1 个 tool_use: {:?}",
            tools
        );
        assert_eq!(tools[0].0, "exec_command", "name 应为 exec_command");
        let parsed: serde_json::Value =
            serde_json::from_str(&tools[0].1).expect("input 应为合法 JSON");
        assert!(
            parsed["cmd"].as_str().unwrap_or("").contains("pytest"),
            "cmd 参数应完整保留: {:?}",
            parsed
        );
        assert_eq!(parsed["yield_time_ms"], "60000", "yield_time_ms 参数应保留");
        // 关键：字面 <invoke> 不应泄漏到 text
        let text = collect_text_content(&all);
        assert!(
            !text.contains("<invoke name=\"exec_command\">"),
            "字面 <invoke> 不应泄漏到文本: {:?}",
            text
        );
        // count stray token 也不应泄漏
        assert!(
            !text.contains("\ncount\n") && !text.ends_with("count"),
            "count stray token 不应泄漏: {:?}",
            text
        );
    }

    // ---- 复读熔断 (repeat guard)：root cause = Opus 长上下文退化复读 ----

    /// 🔴→🟢 复现真实泄漏：模型一句正常话后无限复读 `count`（thread 019ea4e9 的真账）。
    /// 熔断后吐出的 count 数必须远小于喂入的数量，且不撑满输出。
    #[test]
    fn repeat_guard_trips_on_count_flood() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        // 真实形态：正常话 + call + 海量 count（这里用 5000 次模拟 3.2 万次）
        let mut payload = String::from("先看 crawlee 状态。\n\ncall\n\n");
        for _ in 0..5000 {
            payload.push_str("count\n\n");
        }
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(&payload));
        all.extend(ctx.generate_final_events());

        let text = collect_text_content(&all);
        let emitted_counts = text.matches("count").count();
        assert!(
            emitted_counts < 64,
            "复读应被熔断：吐出的 count 数应远小于喂入的 5000，实际={}",
            emitted_counts
        );
        // 正常开头那句话必须保留（熔断不能误伤正文）
        assert!(
            text.contains("先看 crawlee 状态"),
            "熔断不应误伤正常正文: {:?}",
            &text[..text.len().min(80)]
        );
    }

    /// 回归真实样本：模型在长上下文中连续复读 `course` 时必须触发熔断。
    #[test]
    fn repeat_guard_trips_on_course_flood() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut payload = String::from("旧格式迁移正确。\n\n");
        for _ in 0..5000 {
            payload.push_str("course\n\n");
        }

        let mut all = ctx.process_assistant_response(&payload);
        all.extend(ctx.generate_final_events());

        let text = collect_text_content(&all);
        let emitted_courses = text.matches("course").count();
        assert!(
            emitted_courses < 64,
            "course 复读应被熔断：实际吐出 course={}",
            emitted_courses
        );
        assert!(
            text.contains("旧格式迁移正确"),
            "熔断不应误伤正常正文: {:?}",
            &text[..text.len().min(80)]
        );
    }

    /// 🟢 不误伤：正常工具调用前的 1 个引导词 `count` + 真 <invoke> 仍被正常捞回。
    #[test]
    fn repeat_guard_does_not_trip_on_single_stray_token() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();
        let payload =
            "count\n<invoke name=\"exec_command\"><parameter name=\"cmd\">ls</parameter></invoke>";
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(payload));
        all.extend(ctx.generate_final_events());
        let tools = collect_tool_uses(&all);
        assert_eq!(
            tools.len(),
            1,
            "单个引导词不应触发熔断，invoke 应正常捞回: {:?}",
            tools
        );
        assert_eq!(tools[0].0, "exec_command");
    }

    /// 🟢 不误伤：正常多行文本里偶尔出现 count 单词（非独占行复读）不熔断。
    #[test]
    fn repeat_guard_does_not_trip_on_normal_prose() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();
        let payload =
            "我数了一下 count = 3，然后继续做别的事。\n这是第二行正常文字。\n第三行也正常。";
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response(payload));
        all.extend(ctx.generate_final_events());
        let text = collect_text_content(&all);
        assert!(
            text.contains("我数了一下"),
            "正常正文不应被熔断: {:?}",
            text
        );
        assert!(
            text.contains("第三行也正常"),
            "正常正文应完整保留: {:?}",
            text
        );
    }

    /// 🟢 跨 chunk 复读也能熔断（流式分片到达，每片一个 count）。
    #[test]
    fn repeat_guard_trips_across_chunks() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();
        let mut all = Vec::new();
        all.extend(ctx.process_assistant_response("call\n\n"));
        for _ in 0..2000 {
            all.extend(ctx.process_assistant_response("count\n\n"));
        }
        all.extend(ctx.generate_final_events());
        let text = collect_text_content(&all);
        let emitted_counts = text.matches("count").count();
        assert!(
            emitted_counts < 64,
            "跨 chunk 复读也应熔断：实际吐出 count={}",
            emitted_counts
        );
    }

    /// 回归截图中的真实形态：非工具引导词的短 token 也必须被熔断。
    #[test]
    fn repeat_guard_trips_on_generic_short_token_flood() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut payload = String::from("前面的正常回答。\n\n");
        for _ in 0..2000 {
            payload.push_str("33\n");
        }
        let mut all = ctx.process_assistant_response(&payload);
        all.extend(ctx.generate_final_events());

        let text = collect_text_content(&all);
        assert!(ctx.repeat_guard_tripped, "通用短 token 洪水应触发熔断");
        assert!(
            text.matches("33").count() < 64,
            "33 复读不应完整泄漏：实际={}",
            text.matches("33").count()
        );
        assert!(
            text.contains("前面的正常回答"),
            "正常回答不能被误删: {text:?}"
        );
    }

    #[test]
    fn repeat_guard_trips_on_inband_thinking_short_token_flood() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let _ = ctx.generate_initial_events();

        let mut payload = String::from("<thinking>\n");
        for _ in 0..2000 {
            payload.push_str("33\n");
        }
        payload.push_str("</thinking>\n\n最终回答");

        let mut all = ctx.process_assistant_response(&payload);
        all.extend(ctx.generate_final_events());

        let thinking = collect_thinking_content(&all);
        assert!(ctx.repeat_guard_tripped, "带内 thinking 洪水应触发熔断");
        assert!(
            thinking.matches("33").count() < 64,
            "带内 thinking 中的 33 复读不应完整泄漏：实际={}",
            thinking.matches("33").count()
        );
    }

    /// 原生 reasoningContentEvent 直发 thinking_delta，必须和普通文本共用复读熔断。
    #[test]
    fn repeat_guard_trips_on_native_reasoning_short_token_flood() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            test_known_tools(),
        );
        let mut all = ctx.generate_initial_events();

        for _ in 0..2000 {
            all.extend(ctx.process_kiro_event(&Event::ReasoningContent(
                crate::kiro::model::events::ReasoningContentEvent {
                    text: Some("33\n".to_string()),
                    signature: None,
                    redacted_content: None,
                },
            )));
        }
        all.extend(ctx.generate_final_events());

        let thinking = collect_thinking_content(&all);
        assert!(ctx.repeat_guard_tripped, "原生 thinking 洪水应触发熔断");
        assert!(
            thinking.matches("33").count() < 64,
            "原生 thinking 中的 33 复读不应完整泄漏：实际={}",
            thinking.matches("33").count()
        );
    }

    // ---- 块级复读熔断 (collapse_repeated_short_line_floods)：覆盖 web_search loop 路径 ----

    /// 🔴→🟢 块级路径（extract_invoke_content_blocks / web_search loop）也必须熔断短 token 洪水。
    #[test]
    fn extract_blocks_collapses_count_flood() {
        let mut text = String::from("先看 crawlee 状态。\n\ncall\n\n");
        for _ in 0..5000 {
            text.push_str("count\n\n");
        }
        let blocks = extract_invoke_content_blocks(
            &text,
            &test_known_tools(),
            &std::collections::HashMap::new(),
        );
        let joined: String = blocks
            .iter()
            .filter(|b| b["type"] == "text")
            .filter_map(|b| b["text"].as_str())
            .collect();
        let emitted = joined.matches("count").count();
        assert!(emitted < 64, "块级路径应折叠 count 洪水：实际={}", emitted);
        assert!(
            joined.contains("先看 crawlee 状态"),
            "正常正文应保留: {:?}",
            &joined[..joined.len().min(60)]
        );
    }

    /// 🟢 块级不误伤：单个引导词 count + 真 invoke 仍被捞回。
    #[test]
    fn extract_blocks_keeps_single_stray_and_reclaims() {
        let text = "count\n<invoke name=\"exec_command\">\n<parameter name=\"cmd\">ls</parameter>\n</invoke>";
        let blocks = extract_invoke_content_blocks(
            text,
            &test_known_tools(),
            &std::collections::HashMap::new(),
        );
        assert!(
            blocks
                .iter()
                .any(|b| b["type"] == "tool_use" && b["name"] == "exec_command"),
            "单个引导词不应触发折叠，invoke 应捞回: {:?}",
            blocks
        );
    }

    #[test]
    fn non_stream_repeat_guard_preserves_repeated_lines_inside_invoke_parameters() {
        let mut text =
            String::from("<invoke name=\"exec_command\"><parameter name=\"cmd\">apply_patch\n");
        for _ in 0..64 {
            text.push_str("33\n");
        }
        text.push_str("</parameter></invoke>");

        let collapsed = collapse_repeated_short_line_floods(&text);

        assert_eq!(collapsed.as_ref(), text);
    }

    #[test]
    fn test_native_reasoning_event_emits_thinking_with_signature() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let mut all_events = ctx.generate_initial_events();

        all_events.extend(ctx.process_kiro_event(&Event::ReasoningContent(
            crate::kiro::model::events::ReasoningContentEvent {
                text: Some("native reasoning".to_string()),
                signature: Some("real-signature".to_string()),
                redacted_content: None,
            },
        )));
        all_events.extend(ctx.process_assistant_response("final answer"));
        all_events.extend(ctx.generate_final_events());

        assert_eq!(collect_thinking_content(&all_events), "native reasoning");
        assert_eq!(collect_text_content(&all_events), "final answer");
        assert!(all_events.iter().any(|e| {
            e.event == "content_block_delta"
                && e.data["delta"]["type"] == "signature_delta"
                && e.data["delta"]["signature"] == "real-signature"
        }));
    }

    #[test]
    fn test_native_reasoning_signature_only_applies_to_next_thinking_text() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let mut all_events = ctx.generate_initial_events();

        all_events.extend(ctx.process_kiro_event(&Event::ReasoningContent(
            crate::kiro::model::events::ReasoningContentEvent {
                text: None,
                signature: Some("signature-before-text".to_string()),
                redacted_content: None,
            },
        )));
        all_events.extend(ctx.process_kiro_event(&Event::ReasoningContent(
            crate::kiro::model::events::ReasoningContentEvent {
                text: Some("delayed native reasoning".to_string()),
                signature: None,
                redacted_content: None,
            },
        )));
        all_events.extend(ctx.generate_final_events());

        assert_eq!(
            collect_thinking_content(&all_events),
            "delayed native reasoning"
        );
        assert!(all_events.iter().any(|e| {
            e.event == "content_block_delta"
                && e.data["delta"]["type"] == "signature_delta"
                && e.data["delta"]["signature"] == "signature-before-text"
        }));
    }

    #[test]
    fn test_unsigned_native_reasoning_omits_signature_delta() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let mut all_events = ctx.generate_initial_events();

        all_events.extend(ctx.process_kiro_event(&Event::ReasoningContent(
            crate::kiro::model::events::ReasoningContentEvent {
                text: Some("unsigned native reasoning".to_string()),
                signature: None,
                redacted_content: None,
            },
        )));
        all_events.extend(ctx.process_assistant_response("final answer"));
        all_events.extend(ctx.generate_final_events());

        assert_eq!(
            collect_thinking_content(&all_events),
            "unsigned native reasoning"
        );
        assert_eq!(collect_text_content(&all_events), "final answer");
        assert!(!all_events.iter().any(|e| {
            e.event == "content_block_delta" && e.data["delta"]["type"] == "signature_delta"
        }));
    }

    #[test]
    fn test_native_reasoning_is_not_text_when_thinking_disabled() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            false,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let mut all_events = ctx.generate_initial_events();

        all_events.extend(ctx.process_kiro_event(&Event::ReasoningContent(
            crate::kiro::model::events::ReasoningContentEvent {
                text: Some("visible reasoning fallback".to_string()),
                signature: Some("ignored-signature".to_string()),
                redacted_content: Some("ignored-redacted".to_string()),
            },
        )));
        all_events.extend(ctx.generate_final_events());

        // thinking 关闭时推理被丢弃，既不作为 thinking 也不降级为 text。
        assert_eq!(collect_text_content(&all_events), "");
        assert_eq!(collect_thinking_content(&all_events), "");
        // 整个事件流里不得出现推理原文，否则客户端回放会把它带回历史正文。
        let serialized = all_events
            .iter()
            .map(|e| e.data.to_string())
            .collect::<String>();
        assert!(
            !serialized.contains("visible reasoning fallback"),
            "推理原文泄漏进事件流: {serialized}"
        );
        assert!(!all_events.iter().any(|e| {
            e.event == "content_block_delta" && e.data["delta"]["type"] == "signature_delta"
        }));
        assert!(!all_events.iter().any(|e| {
            e.event == "content_block_start"
                && e.data["content_block"]["type"] == "redacted_thinking"
        }));
    }

    #[test]
    fn test_native_redacted_thinking_is_ordered_between_thinking_and_text() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let mut all_events = ctx.generate_initial_events();

        all_events.extend(ctx.process_kiro_event(&Event::ReasoningContent(
            crate::kiro::model::events::ReasoningContentEvent {
                text: Some("native reasoning".to_string()),
                signature: Some("real-signature".to_string()),
                redacted_content: None,
            },
        )));
        all_events.extend(ctx.process_kiro_event(&Event::ReasoningContent(
            crate::kiro::model::events::ReasoningContentEvent {
                text: None,
                signature: None,
                redacted_content: Some("encrypted-thinking".to_string()),
            },
        )));
        all_events.extend(ctx.process_assistant_response("final answer"));
        all_events.extend(ctx.generate_final_events());

        let (_, thinking_idx) = block_start_position(&all_events, "thinking");
        let thinking_stop_pos = block_stop_position(&all_events, thinking_idx);
        let (redacted_start_pos, redacted_idx) =
            block_start_position(&all_events, "redacted_thinking");
        let redacted_stop_pos = block_stop_position(&all_events, redacted_idx);
        let (text_start_pos, _) = block_start_position(&all_events, "text");

        assert!(
            thinking_stop_pos < redacted_start_pos,
            "thinking block must close before redacted_thinking starts"
        );
        assert!(
            redacted_stop_pos < text_start_pos,
            "redacted_thinking block must close before text starts"
        );
        assert_eq!(collect_thinking_content(&all_events), "native reasoning");
        assert_eq!(collect_text_content(&all_events), "final answer");
    }

    #[test]
    fn test_native_reasoning_event_emits_redacted_thinking() {
        let mut ctx = StreamContext::new_with_thinking(
            "test-model",
            1,
            true,
            HashMap::new(),
            std::collections::HashSet::new(),
        );
        let mut all_events = ctx.generate_initial_events();

        all_events.extend(ctx.process_kiro_event(&Event::ReasoningContent(
            crate::kiro::model::events::ReasoningContentEvent {
                text: None,
                signature: None,
                redacted_content: Some("encrypted-thinking".to_string()),
            },
        )));
        all_events.extend(ctx.generate_final_events());

        assert!(all_events.iter().any(|e| {
            e.event == "content_block_start"
                && e.data["content_block"]["type"] == "redacted_thinking"
                && e.data["content_block"]["data"] == "encrypted-thinking"
        }));
    }
}
