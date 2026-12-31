#include "tool_format.h"

#include "channel_filter.h"

#include <CommonCrypto/CommonDigest.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <stdexcept>

namespace qinf::tools {

namespace {

[[noreturn]] void refuse(const std::string& field, const std::string& expected,
                         const std::string& actual) {
    throw std::invalid_argument("'" + field + "': expected " + expected + ", actual: " + actual);
}

// ── Python / Jinja value semantics ───────────────────────────────────────────
// The templates were written for Hugging Face's renderer (jinja2 on Python
// values); these reproduce the few behaviours the tool paths depend on.

// Python str.strip() whitespace: ASCII \t\n\v\f\r, \x1c-\x1f, space, and the
// Unicode White_Space code points.
bool py_space(uint32_t c) {
    return c == ' ' || (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x1f) || c == 0x85 ||
           c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 ||
           c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

// The code point starting at s[i] and its byte length (invalid UTF-8 → the
// byte itself, length 1: never whitespace, so never stripped).
uint32_t cp_at(const std::string& s, size_t i, size_t& len) {
    const auto b = [&](size_t k) { return static_cast<unsigned char>(s[k]); };
    const unsigned char c = b(i);
    if (c < 0x80) { len = 1; return c; }
    const size_t n = (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xe ? 3 : (c >> 3) == 0x1e ? 4 : 1;
    if (n == 1 || i + n > s.size()) { len = 1; return c; }
    uint32_t cp = c & (0xff >> (n + 1));
    for (size_t k = 1; k < n; ++k) {
        if ((b(i + k) & 0xc0) != 0x80) { len = 1; return c; }
        cp = (cp << 6) | (b(i + k) & 0x3f);
    }
    len = n;
    return cp;
}

// Jinja `|trim` = Python str.strip().
std::string py_strip(const std::string& s) {
    size_t a = 0, len = 0;
    while (a < s.size() && py_space(cp_at(s, a, len))) a += len;
    size_t e = s.size();
    while (e > a) {
        size_t start = e - 1;   // back up to the start of the last code point
        while (start > a && (static_cast<unsigned char>(s[start]) & 0xc0) == 0x80) --start;
        if (!py_space(cp_at(s, start, len)) || start + len != e) break;
        e = start;
    }
    return s.substr(a, e - a);
}

std::string lstrip_nl(const std::string& s) {
    const size_t a = s.find_first_not_of('\n');
    return a == std::string::npos ? "" : s.substr(a);
}
std::string rstrip_nl(const std::string& s) {
    const size_t e = s.find_last_not_of('\n');
    return e == std::string::npos ? "" : s.substr(0, e + 1);
}
std::string strip_nl(const std::string& s) { return lstrip_nl(rstrip_nl(s)); }

bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
bool ends_with(const std::string& s, const std::string& p) {
    return s.size() >= p.size() && s.compare(s.size() - p.size(), p.size(), p) == 0;
}

// Python repr(float): the shortest digits that round-trip, fixed notation for
// a decimal point position in (-4, 16], exponent notation (two-digit minimum)
// otherwise.
std::string py_float_repr(double x) {
    char buf[40];
    for (int p = 1; p <= 17; ++p) {
        std::snprintf(buf, sizeof(buf), "%.*e", p - 1, x);
        if (std::strtod(buf, nullptr) == x) break;
    }
    std::string s = buf;
    std::string sign;
    if (s[0] == '-') { sign = "-"; s.erase(0, 1); }
    const size_t epos = s.find('e');
    const int exp10 = std::atoi(s.c_str() + epos + 1);
    std::string digits = s.substr(0, epos);
    digits.erase(std::remove(digits.begin(), digits.end(), '.'), digits.end());
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
    const int decpt = exp10 + 1;
    const int nd = static_cast<int>(digits.size());
    if (decpt > -4 && decpt <= 16) {
        if (decpt <= 0) return sign + "0." + std::string(-decpt, '0') + digits;
        if (decpt >= nd) return sign + digits + std::string(decpt - nd, '0') + ".0";
        return sign + digits.substr(0, decpt) + "." + digits.substr(decpt);
    }
    char e[8];
    std::snprintf(e, sizeof(e), "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
    return sign + digits.substr(0, 1) + (nd > 1 ? "." + digits.substr(1) : "") + e;
}

// Python str() of a scalar — Jinja `{{ v }}` and `v|string`.
std::string py_str(const ojson& v, const std::string& field) {
    if (v.is_string())          return v.get<std::string>();
    if (v.is_boolean())         return v.get<bool>() ? "True" : "False";
    if (v.is_null())            return "None";
    if (v.is_number_unsigned()) return std::to_string(v.get<uint64_t>());
    if (v.is_number_integer())  return std::to_string(v.get<int64_t>());
    if (v.is_number_float())    return py_float_repr(v.get<double>());
    refuse(field, "a string, number, boolean or null", std::string("a ") + v.type_name());
}

// Python json.dumps(v, ensure_ascii=False) — the `tojson` filter Hugging Face
// installs: ", " and ": " separators, the given key order, only the JSON
// escapes (non-ASCII kept, control characters as lowercase \u00xx).
void py_dumps_into(const ojson& v, std::string& out) {
    switch (v.type()) {
    case ojson::value_t::object: {
        out += '{';
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            py_dumps_into(ojson(it.key()), out);
            out += ": ";
            py_dumps_into(it.value(), out);
        }
        out += '}';
        return;
    }
    case ojson::value_t::array: {
        out += '[';
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) out += ", ";
            py_dumps_into(v[i], out);
        }
        out += ']';
        return;
    }
    case ojson::value_t::string: {
        out += '"';
        for (const char ch : v.get_ref<const std::string&>()) {
            const unsigned char c = static_cast<unsigned char>(ch);
            switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            default:
                if (c < 0x20) {
                    char e[8];
                    std::snprintf(e, sizeof(e), "\\u%04x", c);
                    out += e;
                } else {
                    out += ch;
                }
            }
        }
        out += '"';
        return;
    }
    case ojson::value_t::boolean: out += v.get<bool>() ? "true" : "false"; return;
    case ojson::value_t::null:    out += "null"; return;
    case ojson::value_t::number_float: out += py_float_repr(v.get<double>()); return;
    case ojson::value_t::number_unsigned: out += std::to_string(v.get<uint64_t>()); return;
    case ojson::value_t::number_integer:  out += std::to_string(v.get<int64_t>()); return;
    default: refuse("tojson", "a JSON value", v.type_name());
    }
}

std::string py_dumps(const ojson& v) {
    std::string out;
    py_dumps_into(v, out);
    return out;
}

// Jinja truthiness of an optional member: absent, null, false, 0, "" and empty
// containers are false.
bool truthy(const ojson& obj, const char* key) {
    if (!obj.is_object() || !obj.contains(key)) return false;
    const ojson& v = obj[key];
    if (v.is_null())    return false;
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number())  return v.get<double>() != 0.0;
    if (v.is_string() || v.is_array() || v.is_object()) return !v.empty();
    return true;
}

std::string ascii_upper(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

// Jinja `|dictsort`: the items sorted by key, case-insensitively, stable.
std::vector<std::pair<std::string, const ojson*>> dictsort(const ojson& obj) {
    std::vector<std::pair<std::string, const ojson*>> items;
    for (auto it = obj.begin(); it != obj.end(); ++it) items.emplace_back(it.key(), &it.value());
    std::stable_sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
        const std::string x = a.first, y = b.first;
        return std::lexicographical_compare(x.begin(), x.end(), y.begin(), y.end(), [](char p, char q) {
            return std::tolower(static_cast<unsigned char>(p)) < std::tolower(static_cast<unsigned char>(q));
        });
    });
    return items;
}

// ── Shared request checks ────────────────────────────────────────────────────
// Every dialect renders the same conversation shapes; what one template would
// silently drop (a tool result with no matching call — Gemma renders tool
// results only through their call) is refused for all, so the contract does
// not depend on the family.

// system_anywhere: the template renders every system message as its own turn
// (Qwen4); every other measured template merges or drops a later one, so it
// is refused there.
void check_chat(const ToolChat& chat, bool system_anywhere = false) {
    // Undeclared tools (tool_choice none, or a history-only request with no
    // tools — a client summarising a tool conversation) render the template's
    // no-tools branch, so the list may be empty then.
    if (!chat.tools.is_array() || (chat.declare_tools && chat.tools.empty()))
        refuse("tools", "a non-empty array", chat.tools.is_array() ? "an empty array" : chat.tools.type_name());
    for (size_t i = 0; i < chat.tools.size(); ++i) {
        const ojson& t = chat.tools[i];
        const std::string at = "tools[" + std::to_string(i) + "]";
        if (!t.is_object() || !t.contains("function") || !t["function"].is_object())
            refuse(at + ".function", "an object", t.is_object() && t.contains("function")
                                                      ? t["function"].type_name() : "absent");
        if (!t["function"].contains("name") || !t["function"]["name"].is_string())
            refuse(at + ".function.name", "a string", "absent or not a string");
    }
    if (chat.messages.empty()) refuse("messages", "at least one message", "none");
    bool has_user = false;
    for (size_t i = 0; i < chat.messages.size(); ++i) {
        const ToolTurn& m = chat.messages[i];
        const std::string at = "messages[" + std::to_string(i) + "]";
        if (m.role == "user") has_user = true;
        if (m.role == "system") {
            if (i != 0 && !system_anywhere)
                refuse(at + ".role", "\"system\" only as the first message", "\"system\" at " + std::to_string(i));
        } else if (m.role != "user" && m.role != "assistant" && m.role != "tool") {
            refuse(at + ".role", "\"system\", \"user\", \"assistant\" or \"tool\"", "\"" + m.role + "\"");
        }
        if (m.role != "assistant" && !m.tool_calls.empty())
            refuse(at + ".tool_calls", "absent on a \"" + m.role + "\" message", "an array of " +
                   std::to_string(m.tool_calls.size()));
        if (m.role != "assistant" && m.reasoning)
            refuse(at + ".reasoning_content", "absent on a \"" + m.role + "\" message", "a string");
        for (size_t k = 0; k < m.tool_calls.size(); ++k) {
            const ToolCall& c = m.tool_calls[k];
            const std::string ck = at + ".tool_calls[" + std::to_string(k) + "]";
            if (c.name.empty()) refuse(ck + ".function.name", "a non-empty name", "\"\"");
            if (!c.arguments.is_object())
                refuse(ck + ".function.arguments", "a JSON object", c.arguments.type_name());
        }
        if (m.role == "tool") {
            size_t j = i;
            while (j > 0 && chat.messages[j - 1].role == "tool") --j;
            if (j == 0 || chat.messages[j - 1].role != "assistant" || chat.messages[j - 1].tool_calls.empty())
                refuse(at, "a tool result following an assistant message with tool_calls",
                       j == 0 ? "the first message" : "after a \"" + chat.messages[j - 1].role + "\" message");
            const auto& calls = chat.messages[j - 1].tool_calls;
            if (std::none_of(calls.begin(), calls.end(), [&](const ToolCall& c) { return c.id == m.tool_call_id; }))
                refuse(at + ".tool_call_id", "the id of a call in messages[" + std::to_string(j - 1) + "]",
                       "\"" + m.tool_call_id + "\"");
        }
    }
    if (!has_user) refuse("messages", "at least one \"user\" message", "none");
}

void refuse_kwarg_absent_from_template(const std::optional<bool>& v, const char* name) {
    if (v) refuse(name, "absent (this checkpoint's template has no such switch)", *v ? "true" : "false");
}
void refuse_kwarg_absent_from_template(const std::optional<std::string>& v, const char* name) {
    if (v) refuse(name, "absent (this checkpoint's template has no such switch)", "\"" + *v + "\"");
}

// ── Parsing the reply ────────────────────────────────────────────────────────

[[noreturn]] void bad_call(const std::string& where, const std::string& expected,
                           const std::string& actual) {
    throw ToolCallError(where + ": expected " + expected + ", actual: " + actual);
}

// A short, quoted look at the text at `pos`, for an error message.
std::string snippet(const std::string& s, size_t pos) {
    std::string t = s.substr(pos, 40);
    return ojson(t).dump(-1, ' ', false, ojson::error_handler_t::replace) +
           (pos + 40 < s.size() ? "..." : "") + " (offset " + std::to_string(pos) + ")";
}

size_t skip_ws(const std::string& s, size_t pos) {
    while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
    return pos;
}

bool at(const std::string& s, size_t pos, const std::string& lit) { return s.compare(pos, lit.size(), lit) == 0; }

// The reasoning block at the head of a Qwen reply. `opened`: the generation
// prompt already wrote "<think>\n", so the reply starts inside it. Otherwise a
// reply may still open one itself. Reasoning ends at "</think>" or — the model
// skipping the closer — at the first call opener; with neither, the whole
// reply is reasoning (a truncated thought, not a malformed call).
size_t split_think(const std::string& text, bool opened, const std::string& opener, std::string& reasoning) {
    size_t start = 0;
    if (!opened) {
        const size_t p = skip_ws(text, 0);
        if (!at(text, p, "<think>")) return 0;
        start = p + 7;
    }
    const size_t close = text.find("</think>", start);
    const size_t call  = text.find(opener, start);
    if (close != std::string::npos && (call == std::string::npos || close < call)) {
        reasoning = py_strip(text.substr(start, close - start));
        return close + 8;
    }
    const size_t end = call == std::string::npos ? text.size() : call;
    reasoning = py_strip(text.substr(start, end - start));
    return end;
}

const ojson* tool_named(const ojson& tools, const std::string& name) {
    for (const ojson& t : tools)
        if (t["function"]["name"] == name) return &t;
    return nullptr;
}

// The tool's parameters schema, or null when it declares none.
const ojson* params_of(const ojson& tool) {
    const ojson& f = tool["function"];
    return f.contains("parameters") && f["parameters"].is_object() ? &f["parameters"] : nullptr;
}

const ojson* property_schema(const ojson* params, const std::string& key) {
    if (!params || !params->contains("properties") || !(*params)["properties"].is_object()) return nullptr;
    const ojson& props = (*params)["properties"];
    return props.contains(key) && props[key].is_object() ? &props[key] : nullptr;
}

// The JSON types a schema declares ("type": a name or a list of names).
std::vector<std::string> schema_types(const ojson* schema) {
    std::vector<std::string> out;
    if (!schema || !schema->contains("type")) return out;
    const ojson& t = (*schema)["type"];
    if (t.is_string()) out.push_back(t.get<std::string>());
    else if (t.is_array())
        for (const ojson& x : t) if (x.is_string()) out.push_back(x.get<std::string>());
    return out;
}

bool has_type(const std::vector<std::string>& ts, const char* t) {
    return std::find(ts.begin(), ts.end(), t) != ts.end();
}

bool is_of_type(const ojson& v, const std::string& t) {
    if (t == "string")  return v.is_string();
    if (t == "boolean") return v.is_boolean();
    if (t == "null")    return v.is_null();
    if (t == "object")  return v.is_object();
    if (t == "array")   return v.is_array();
    if (t == "number")  return v.is_number();
    if (t == "integer") return v.is_number_integer() || (v.is_number_float() && v.get<double>() == static_cast<double>(static_cast<int64_t>(v.get<double>())));
    return true;   // a type this subset does not check
}

std::string join_types(const std::vector<std::string>& ts) {
    std::string s;
    for (size_t i = 0; i < ts.size(); ++i) s += (i ? " or " : "") + ts[i];
    return s;
}

// The checked schema subset (T5): required present, no unknown parameter under
// additionalProperties:false, each top-level value of its declared type and in
// its enum.
void check_arguments(const ParsedCall& c, const std::string& where, const ojson& tool) {
    const ojson* params = params_of(tool);
    if (!params) return;
    if (params->contains("required") && (*params)["required"].is_array())
        for (const ojson& r : (*params)["required"])
            if (r.is_string() && !c.arguments.contains(r.get<std::string>()))
                bad_call(where + ".arguments." + r.get<std::string>(), "present (required)", "absent");
    const bool closed = params->contains("additionalProperties") && (*params)["additionalProperties"] == false;
    for (auto it = c.arguments.begin(); it != c.arguments.end(); ++it) {
        const std::string field = where + ".arguments." + it.key();
        const ojson* ps = property_schema(params, it.key());
        if (!ps) {
            if (closed) bad_call(field, "no such parameter (additionalProperties is false)", "present");
            continue;
        }
        const auto ts = schema_types(ps);
        if (!ts.empty() && std::none_of(ts.begin(), ts.end(), [&](const std::string& t) { return is_of_type(it.value(), t); }))
            bad_call(field, join_types(ts), std::string("a ") + it.value().type_name() + " " + it.value().dump());
        if (ps->contains("enum") && (*ps)["enum"].is_array()) {
            const ojson& e = (*ps)["enum"];
            if (std::find(e.begin(), e.end(), it.value()) == e.end())
                bad_call(field, "one of " + e.dump(), it.value().dump());
        }
    }
}

// Qwen-XML values are raw text: type them by the parameter's schema, as the
// qwen3_coder parsers of vLLM and llama.cpp do — a string parameter keeps the
// text; otherwise the text is read as the declared JSON type (booleans also in
// the Python spelling the history renders, True/False/None); a union tries its
// non-string types first and falls back to the text when string is allowed.
ojson type_xml_value(const std::string& raw, const ojson* schema, const std::string& field) {
    const auto ts = schema_types(schema);
    if (ts.empty() || (ts.size() == 1 && ts[0] == "string")) return raw;
    const std::string t = py_strip(raw);
    if (has_type(ts, "null") && (t == "null" || t == "None")) return nullptr;
    if (has_type(ts, "boolean")) {
        if (t == "true" || t == "True") return true;
        if (t == "false" || t == "False") return false;
    }
    const ojson j = ojson::parse(t, nullptr, /*allow_exceptions=*/false);
    if (!j.is_discarded())
        for (const std::string& ty : ts)
            if (ty != "string" && ty != "null" && ty != "boolean" && is_of_type(j, ty)) return j;
    if (has_type(ts, "string")) return raw;
    bad_call(field, join_types(ts), ojson(raw).dump());
}

// A parsed call joins the reply: its tool looked up, its arguments checked.
void keep_call(ParsedCall c, const std::string& where, const ToolChat& chat, ParsedReply& r) {
    const ojson* tool = tool_named(chat.tools, c.name);
    if (!tool && chat.allow_undeclared_calls) {
        c.undeclared = true;   // passed through; no schema to check
    } else if (!tool) {
        std::string names;
        for (const ojson& t : chat.tools) names += (names.empty() ? "" : ", ") + t["function"]["name"].get<std::string>();
        bad_call(where + ".name", "one of the request's tools (" + names + ")", "\"" + c.name + "\"");
    }
    if (tool) check_arguments(c, where, *tool);
    r.calls.push_back(std::move(c));
}

// Calls follow one another separated only by whitespace; after the last only
// whitespace or a trailer (the end-of-turn marker the server may leave) may
// follow — text after a call is not an answer the template ever renders.
template <typename ParseOne>
void parse_calls(const std::string& text, size_t pos, const std::string& opener,
                 const std::vector<std::string>& trailers, ParsedReply& r, const ToolChat& chat,
                 ParseOne parse_one) {
    while (pos != std::string::npos) {
        const std::string where = "tool_calls[" + std::to_string(r.calls.size()) + "]";
        ParsedCall c;
        const size_t end = parse_one(text, pos, where, c);
        keep_call(std::move(c), where, chat, r);
        pos = skip_ws(text, end);
        if (pos == text.size()) break;
        if (at(text, pos, opener)) continue;
        bool trailer = false;
        for (const std::string& t : trailers)
            if (at(text, pos, t) && skip_ws(text, pos + t.size()) == text.size()) trailer = true;
        if (trailer) break;
        bad_call("after " + where, "another " + opener + " or the end of the reply", snippet(text, pos));
    }
}

// ── Grammars for tool_choice "required" / a named function (P4) ─────────────
// GBNF in the subset GrammarVocab parses: literals, character classes (bytes,
// negatable), groups, * + ?, alternation. A free-text span that must stop at a
// closing literal is written as "no prefix of the closer, then the closer";
// its classes also exclude the closer's first character, so the closer can
// never be swallowed as text (the price: that character cannot repeat right
// before the closer).

std::string gbnf_lit(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n";  break;
        case '\r': out += "\\r";  break;
        case '\t': out += "\\t";  break;
        default:   out += c;
        }
    }
    return out + "\"";
}

// JSON, plus the bounded whitespace every format allows between parts (up to
// 3 characters; twice that before the call, where the model may end a
// reasoning block or blank content with a few newlines). Whitespace is
// LITERALS, not a character class: GrammarVocab marks every token whose first
// character is in a standalone class as valid (its known too-permissive spot,
// grammar_vocab.cpp), so a class here let " Sure" open a "required" reply —
// the token is allowed, the grammar dies on its tail, the slot is forced to
// stop. Literal alternatives are checked through the whole token.
const char* kJsonRules = R"(json-value ::= json-object | json-array | json-string | json-number | "true" | "false" | "null"
json-object ::= "{" ws ( json-string ws ":" ws json-value ( ws "," ws json-string ws ":" ws json-value )* )? ws "}"
json-array ::= "[" ws ( json-value ( ws "," ws json-value )* )? ws "]"
json-string ::= "\"" ( [^"\\] | "\\" ["\\/bfnrt] | "\\u" hex hex hex hex )* "\""
hex ::= [0-9a-fA-F]
json-number ::= "-"? ( "0" | [1-9] [0-9]* ) ( "." [0-9]+ )? ( [eE] [-+]? [0-9]+ )?
json-int ::= "-"? ( "0" | [1-9] [0-9]* )
ws ::= ( "\t" | " " | "\n" | "  " | " \n" | "\n " | "\n\n" | "   " | "  \n" | " \n " | " \n\n" | "\n  " | "\n \n" | "\n\n " | "\n\n\n" )?
)";

// The tools a grammar may call: all of them, or the one named.
std::vector<const ojson*> grammar_tools(const ToolChat& chat, const std::string* only) {
    std::vector<const ojson*> out;
    for (const ojson& t : chat.tools)
        if (!only || t["function"]["name"] == *only) out.push_back(&t);
    if (out.empty())
        refuse("tool_choice.function.name", "the name of one of the request's tools", "\"" + *only + "\"");
    return out;
}

// A string enum as literal alternatives, or "" when the schema has none (or a
// non-string member).
std::string enum_alternatives(const ojson* schema, const std::function<std::string(const std::string&)>& lit) {
    if (!schema || !schema->contains("enum") || !(*schema)["enum"].is_array() || (*schema)["enum"].empty()) return "";
    std::string alts;
    for (const ojson& e : (*schema)["enum"]) {
        if (!e.is_string()) return "";
        alts += (alts.empty() ? "" : " | ") + lit(e.get<std::string>());
    }
    return "( " + alts + " )";
}

// The value expression for a parameter, by its declared types. `text` is the
// format's free string, `str_enum` its quoted enum (or ""), `obj`/`arr` its
// object and array rules, `booleans` its boolean spellings.
std::string typed_value(const ojson* schema, const std::string& text, const std::string& str_enum,
                        const std::string& obj, const std::string& arr, const std::string& booleans,
                        const std::string& null_rule, const std::string& any) {
    const auto ts = schema_types(schema);
    if (ts.empty()) return str_enum.empty() ? any : str_enum;
    std::vector<std::string> alts;
    for (const std::string& t : ts) {
        if (t == "string")       alts.push_back(str_enum.empty() ? text : str_enum);
        else if (t == "integer") alts.push_back("json-int");
        else if (t == "number")  alts.push_back("json-number");
        else if (t == "boolean") alts.push_back(booleans);
        else if (t == "null")    alts.push_back(null_rule);
        else if (t == "object")  alts.push_back(obj);
        else if (t == "array")   alts.push_back(arr);
        else                     alts.push_back(any);
    }
    if (alts.size() == 1) return alts[0];
    std::string s = "( ";
    for (size_t i = 0; i < alts.size(); ++i) s += (i ? " | " : "") + alts[i];
    return s + " )";
}

// A Qwen-XML string value in a forced call: any text, except a line after the
// first that starts with "</parameter>" (that is the closer). Lines may start
// with '<'. A quoted "</parameter>" elsewhere stays text; followed only by whitespace and then
// "<parameter=" or "</function>" it is read as the closer (value_end) — the one
// case where this grammar lets through more than parse gives back.
// Shape: every rule keeps at most one continuing alternative and puts it last.
// GrammarVocab also offers the alternatives AFTER a finished sequence or rule
// reference, so any other shape lets the refused line through.
// The first line is free (xml-mid). After each newline: nothing, the start of a
// closer (only a newline or the value's end can follow it), or a line that
// leaves the closer and runs free (xml-resume).
std::string qwen_xml_text_rules() {
    const std::string closer = "</parameter>";
    std::string start, chain;
    for (size_t n = 1; n < closer.size(); ++n) {
        start += gbnf_lit(closer.substr(0, n)) + " | ";
        const std::string c(1, closer[n]);
        chain += "xml-x" + std::to_string(n) + " ::= [^" + c + "\\n]";
        if (n + 1 < closer.size()) chain += " | " + gbnf_lit(c) + " xml-x" + std::to_string(n + 1);
        chain += "\n";
    }
    return "xml-text ::= xml-mid xml-line*\n"
           "xml-mid ::= [^\\n]*\n"
           "xml-line ::= \"\\n\" xml-start?\n"
           "xml-start ::= " + start + "xml-resume\n"
           "xml-resume ::= xml-exit xml-mid\n"
           "xml-exit ::= [^<\\n] | \"<\" xml-x1\n" + chain;
}

// ── HermesJson: Qwen3 ────────────────────────────────────────────────────────

const char* kHermesToolsHead =
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const char* kHermesToolsTail =
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, "
    "\"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n";

class HermesJsonToolFormat : public ToolFormat {
public:
    // How the template tells a real user query from a tool result posted as a
    // user message: Qwen3-0.6B tests that both tags occur, Qwen3-1.7B that the
    // content starts and ends with them.
    enum class ToolResponseTest { Contains, StartsAndEnds };
    explicit HermesJsonToolFormat(ToolResponseTest t) : test_(t) {}
    StreamMarks stream_marks() const override { return {"<tool_call>", {"<think>", "</think>", "<|im_end|>"}}; }
    ToolDialect dialect() const override { return ToolDialect::HermesJson; }
    const char* call_opener() const override { return "<tool_call>"; }
    std::vector<std::string> extra_stops() const override { return {}; }
    const char* system_turn_end() const override { return "<|im_end|>\n"; }

    std::string render(const ToolChat& chat) const override {
        check_chat(chat);
        refuse_kwarg_absent_from_template(chat.preserve_thinking, "preserve_thinking");
        refuse_kwarg_absent_from_template(chat.reasoning_effort, "reasoning_effort");
        const auto& msgs = chat.messages;
        const size_t n = msgs.size();

        std::string out;
        if (chat.declare_tools) {
            out = "<|im_start|>system\n";
            if (msgs[0].role == "system") out += msgs[0].content + "\n\n";
            out += kHermesToolsHead;
            for (const auto& t : chat.tools) out += "\n" + py_dumps(t);
            out += kHermesToolsTail;
        } else if (msgs[0].role == "system") {
            out = "<|im_start|>system\n" + msgs[0].content + "<|im_end|>\n";
        }

        size_t last_query = n - 1;
        for (size_t k = n; k-- > 0;) {
            const std::string& c = msgs[k].content;
            const bool is_result = test_ == ToolResponseTest::Contains
                ? c.find("<tool_response>") != std::string::npos && c.find("</tool_response>") != std::string::npos
                : starts_with(c, "<tool_response>") && ends_with(c, "</tool_response>");
            if (msgs[k].role == "user" && !is_result) { last_query = k; break; }
        }

        for (size_t i = 0; i < n; ++i) {
            const ToolTurn& m = msgs[i];
            if (m.role == "user") {
                out += "<|im_start|>user\n" + m.content + "<|im_end|>\n";
            } else if (m.role == "assistant") {
                std::string content = m.content, reasoning;
                if (m.reasoning) {
                    reasoning = *m.reasoning;
                } else if (content.find("</think>") != std::string::npos) {
                    const std::string before = rstrip_nl(content.substr(0, content.find("</think>")));
                    const size_t open = before.rfind("<think>");
                    reasoning = lstrip_nl(open == std::string::npos ? before : before.substr(open + 7));
                    content = lstrip_nl(content.substr(content.rfind("</think>") + 8));
                }
                if (i > last_query && (i == n - 1 || !reasoning.empty()))
                    out += "<|im_start|>assistant\n<think>\n" + strip_nl(reasoning) + "\n</think>\n\n" +
                           lstrip_nl(content);
                else
                    out += "<|im_start|>assistant\n" + content;
                for (size_t k = 0; k < m.tool_calls.size(); ++k) {
                    if (k > 0 || !content.empty()) out += "\n";
                    out += "<tool_call>\n{\"name\": \"" + m.tool_calls[k].name + "\", \"arguments\": " +
                           py_dumps(m.tool_calls[k].arguments) + "}\n</tool_call>";
                }
                out += "<|im_end|>\n";
            } else if (m.role == "tool") {
                if (i == 0 || msgs[i - 1].role != "tool") out += "<|im_start|>user";
                out += "\n<tool_response>\n" + m.content + "\n</tool_response>";
                if (i == n - 1 || msgs[i + 1].role != "tool") out += "<|im_end|>\n";
            }
        }
        if (chat.add_generation_prompt) {
            out += "<|im_start|>assistant\n";
            if (chat.enable_thinking == false) out += "<think>\n\n</think>\n\n";
        }
        return out;
    }

    // <tool_call>\n{"name": N, "arguments": {...}}\n</tool_call>, repeated.
    ParsedReply parse(const std::string& text, const ToolChat& chat) const override {
        ParsedReply r;
        const size_t pos = split_think(text, /*opened=*/false, "<tool_call>", r.reasoning);
        const size_t first = text.find("<tool_call>", pos);
        r.content = py_strip(text.substr(pos, first == std::string::npos ? std::string::npos : first - pos));
        if (first == std::string::npos) return r;
        parse_calls(text, first, "<tool_call>", {"<|im_end|>"}, r, chat,
                    [](const std::string& s, size_t at_pos, const std::string& where, ParsedCall& c) {
            const size_t body = at_pos + 11;
            const size_t close = s.find("</tool_call>", body);
            if (close == std::string::npos)
                bad_call(where, "a call closed by </tool_call>", "unterminated, " + snippet(s, at_pos));
            const ojson j = ojson::parse(s.substr(body, close - body), nullptr, false);
            if (j.is_discarded() || !j.is_object())
                bad_call(where, "a JSON object {\"name\": ..., \"arguments\": {...}}", snippet(s, body));
            if (!j.contains("name") || !j["name"].is_string())
                bad_call(where + ".name", "a string", j.contains("name") ? j["name"].dump() : "absent");
            c.name = j["name"].get<std::string>();
            c.arguments = j.contains("arguments") ? j["arguments"] : ojson::object();
            if (!c.arguments.is_object())
                bad_call(where + ".arguments", "a JSON object", c.arguments.dump());
            return close + 12;
        });
        return r;
    }

    // root: one <tool_call> of one tool; the arguments any JSON object.
    ToolGrammar grammar(const ToolChat& chat, const std::string* only_tool) const override {
        ToolGrammar g;
        std::string names;
        for (const ojson* t : grammar_tools(chat, only_tool))
            names += (names.empty() ? "" : " | ") +
                     gbnf_lit((*t)["function"]["name"].get<std::string>() + "\", \"arguments\": ");
        g.gbnf = "root ::= ws ws " + gbnf_lit("<tool_call>\n{\"name\": \"") + " ( " + names + " ) json-object " +
                 gbnf_lit("}\n</tool_call>") + "\n" + kJsonRules;
        if (chat.enable_thinking != false) { g.gate_opener = "<think>"; g.gate_closer = "</think>"; }
        return g;
    }

private:
    ToolResponseTest test_;
};

// An XML-like value is raw text with no escaping, so it may itself contain its
// own closer (source code that handles this format does). The closer is the
// first one the call goes on from: the next parameter's opener or the call's end
// follows. With none, the first occurrence, which the caller then reports as
// malformed.
size_t value_end(const std::string& s, size_t v, const std::string& closer,
                 const std::string& next_param, const std::string& call_end) {
    const size_t first = s.find(closer, v);
    for (size_t c = first; c != std::string::npos; c = s.find(closer, c + 1)) {
        const size_t next = skip_ws(s, c + closer.size());
        if (at(s, next, next_param) || at(s, next, call_end)) return c;
    }
    return first;
}

// ── QwenXml: Qwen3.5 / 3.6 / 3.8 ─────────────────────────────────────────────

const char* kXmlToolsHead = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const char* kXmlToolsTail =
    "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
    "</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
    "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must "
    "be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the "
    "function call, but NOT after\n- If there is no function call available, answer the question like "
    "normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
const char* kEffortXhigh =
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
    "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
    "clarity in the final answer.";
const char* kEffortLow =
    "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the "
    "conclusion without unnecessary elaboration.";

class QwenXmlToolFormat : public ToolFormat {
public:
    enum class Preserve { Absent, DefaultOff, DefaultOn };   // the preserve_thinking switch
    struct Params {
        bool     thinking_default_on;    // 3.5: off; 3.6, 3.8: on
        Preserve preserve;               // 3.6: off by default; 3.8-27B: on; others: no switch
        bool     reasoning_effort;       // 3.8-27B: the effort sentence in the system turn
        bool     split_think_in_content; // a "</think>" in an assistant content is split off (not 3.8-27B)
        bool     scalars_as_json;        // a non-string argument prints as JSON (3.8-27B) vs Python str()
        bool     blank_system_turn;      // tools undeclared, a blank system message still opens a
                                         // system turn (3.5, 3.8-9B); 3.6 and 3.8-27B merge it away
    };
    explicit QwenXmlToolFormat(Params p) : p_(p) {}
    StreamMarks stream_marks() const override { return {"<tool_call>", {"<think>", "</think>", "<|im_end|>"}}; }
    ToolDialect dialect() const override { return ToolDialect::QwenXml; }
    const char* call_opener() const override { return "<tool_call>"; }
    std::vector<std::string> extra_stops() const override { return {}; }
    const char* system_turn_end() const override { return "<|im_end|>\n"; }

    std::string render(const ToolChat& chat) const override {
        check_chat(chat);
        if (p_.preserve == Preserve::Absent)
            refuse_kwarg_absent_from_template(chat.preserve_thinking, "preserve_thinking");
        if (!p_.reasoning_effort)
            refuse_kwarg_absent_from_template(chat.reasoning_effort, "reasoning_effort");
        const auto& msgs = chat.messages;
        const size_t n = msgs.size();

        std::string effort;
        if (p_.reasoning_effort && chat.enable_thinking != false) {
            std::string e = chat.reasoning_effort.value_or("xhigh");
            if (e == "high") e = "xhigh";
            if (e != "xhigh" && e != "medium" && e != "low")
                refuse("reasoning_effort", "\"xhigh\", \"high\", \"medium\" or \"low\"", "\"" + e + "\"");
            effort = e == "xhigh" ? kEffortXhigh : e == "low" ? kEffortLow : "";
        } else if (p_.reasoning_effort && chat.reasoning_effort) {
            refuse("reasoning_effort", "absent when enable_thinking is false (the template ignores it)",
                   "\"" + *chat.reasoning_effort + "\"");
        }

        const std::string sys = msgs[0].role == "system" ? py_strip(msgs[0].content) : "";
        std::string out;
        if (chat.declare_tools) {
            out = "<|im_start|>system\n";
            if (!effort.empty()) out += effort + "\n\n";
            out += kXmlToolsHead;
            for (const auto& t : chat.tools) out += "\n" + py_dumps(t);
            out += kXmlToolsTail;
            if (!sys.empty()) out += "\n\n" + sys;
            out += "<|im_end|>\n";
        } else if (!sys.empty() || !effort.empty() || (msgs[0].role == "system" && p_.blank_system_turn)) {
            out = "<|im_start|>system\n" + effort + (!effort.empty() && !sys.empty() ? "\n\n" : "") + sys +
                  "<|im_end|>\n";
        }

        size_t last_query = n;   // check_chat guarantees a user message
        for (size_t k = n; k-- > 0;) {
            if (msgs[k].role != "user") continue;
            const std::string c = py_strip(msgs[k].content);
            if (!(starts_with(c, "<tool_response>") && ends_with(c, "</tool_response>"))) { last_query = k; break; }
        }
        if (last_query == n)
            refuse("messages", "a user query that is not only a <tool_response>", "none");

        const bool preserve = p_.preserve == Preserve::DefaultOn ? chat.preserve_thinking != false
                            : p_.preserve == Preserve::DefaultOff ? chat.preserve_thinking == true
                            : false;
        for (size_t i = 0; i < n; ++i) {
            const ToolTurn& m = msgs[i];
            std::string content = py_strip(m.content);
            if (m.role == "user") {
                out += "<|im_start|>user\n" + content + "<|im_end|>\n";
            } else if (m.role == "assistant") {
                std::string reasoning;
                if (m.reasoning) {
                    reasoning = *m.reasoning;
                } else if (p_.split_think_in_content && content.find("</think>") != std::string::npos) {
                    const std::string before = rstrip_nl(content.substr(0, content.find("</think>")));
                    const size_t open = before.rfind("<think>");
                    reasoning = lstrip_nl(open == std::string::npos ? before : before.substr(open + 7));
                    content = lstrip_nl(content.substr(content.rfind("</think>") + 8));
                }
                reasoning = py_strip(reasoning);
                if (preserve || i > last_query)
                    out += "<|im_start|>assistant\n<think>\n" + reasoning + "\n</think>\n\n" + content;
                else
                    out += "<|im_start|>assistant\n" + content;
                for (size_t k = 0; k < m.tool_calls.size(); ++k) {
                    const ToolCall& c = m.tool_calls[k];
                    if (k == 0)
                        out += (py_strip(content).empty() ? "<tool_call>\n<function=" : "\n\n<tool_call>\n<function=");
                    else
                        out += "\n<tool_call>\n<function=";
                    out += c.name + ">\n";
                    for (auto it = c.arguments.begin(); it != c.arguments.end(); ++it) {
                        const ojson& v = it.value();
                        std::string text;
                        if (p_.scalars_as_json) text = v.is_string() ? v.get<std::string>() : py_dumps(v);
                        else text = (v.is_object() || v.is_array()) ? py_dumps(v)
                                    : py_str(v, "tool_calls[].function.arguments." + it.key());
                        out += "<parameter=" + it.key() + ">\n" + text + "\n</parameter>\n";
                    }
                    out += "</function>\n</tool_call>";
                }
                out += "<|im_end|>\n";
            } else if (m.role == "tool") {
                if (i > 0 && msgs[i - 1].role != "tool") out += "<|im_start|>user";
                out += "\n<tool_response>\n" + content + "\n</tool_response>";
                if (i == n - 1 || msgs[i + 1].role != "tool") out += "<|im_end|>\n";
            }
        }
        if (chat.add_generation_prompt) {
            out += "<|im_start|>assistant\n";
            const bool think = p_.thinking_default_on ? chat.enable_thinking != false
                                                      : chat.enable_thinking == true;
            out += think ? "<think>\n" : "<think>\n\n</think>\n\n";
        }
        return out;
    }

    // <tool_call>\n<function=N>\n<parameter=K>\nV\n</parameter>\n…</function>\n</tool_call>
    ParsedReply parse(const std::string& text, const ToolChat& chat) const override {
        ParsedReply r;
        const size_t pos = split_think(text, reasoning_opened(chat), "<tool_call>", r.reasoning);
        const size_t first = text.find("<tool_call>", pos);
        r.content = py_strip(text.substr(pos, first == std::string::npos ? std::string::npos : first - pos));
        if (first == std::string::npos) return r;
        parse_calls(text, first, "<tool_call>", {"<|im_end|>"}, r, chat,
                    [&chat](const std::string& s, size_t at_pos, const std::string& where, ParsedCall& c) {
            size_t p = skip_ws(s, at_pos + 11);
            if (!at(s, p, "<function="))
                bad_call(where, "<function=NAME> after <tool_call>", snippet(s, p));
            const size_t name_end = s.find('>', p + 10);
            if (name_end == std::string::npos)
                bad_call(where + ".name", "a name closed by '>'", "unterminated, " + snippet(s, p));
            c.name = s.substr(p + 10, name_end - p - 10);
            const ojson* tool = tool_named(chat.tools, c.name);
            const ojson* params = tool ? params_of(*tool) : nullptr;
            c.arguments = ojson::object();
            p = skip_ws(s, name_end + 1);
            while (at(s, p, "<parameter=")) {
                const size_t key_end = s.find('>', p + 11);
                if (key_end == std::string::npos)
                    bad_call(where, "a parameter name closed by '>'", "unterminated, " + snippet(s, p));
                const std::string key = s.substr(p + 11, key_end - p - 11);
                const std::string field = where + ".arguments." + key;
                size_t v = key_end + 1;
                if (at(s, v, "\n")) ++v;   // the template's newline after the tag
                const size_t close = value_end(s, v, "</parameter>", "<parameter=", "</function>");
                if (close == std::string::npos)
                    bad_call(field, "a value closed by </parameter>", "unterminated, " + snippet(s, v));
                std::string raw = s.substr(v, close - v);
                if (!raw.empty() && raw.back() == '\n') raw.pop_back();   // and the one before the closer
                if (c.arguments.contains(key)) bad_call(field, "each parameter once", "a second value");
                c.arguments[key] = type_xml_value(raw, property_schema(params, key), field);
                p = skip_ws(s, close + 12);
            }
            if (!at(s, p, "</function>"))
                bad_call(where, "<parameter=...> or </function>", snippet(s, p));
            p = skip_ws(s, p + 11);
            if (!at(s, p, "</tool_call>"))
                bad_call(where, "</tool_call> after </function>", snippet(s, p));
            return p + 12;
        });
        return r;
    }

    // root: one <tool_call> of one tool; parameter names from its schema (any
    // order — required ones are checked by parse), each value typed by it.
    ToolGrammar grammar(const ToolChat& chat, const std::string* only_tool) const override {
        ToolGrammar g;
        std::string fns, rules;
        const auto tools = grammar_tools(chat, only_tool);
        for (size_t i = 0; i < tools.size(); ++i) {
            const ojson& f = (*tools[i])["function"];
            const std::string fn = "x-fn-" + std::to_string(i), param = "x-param-" + std::to_string(i);
            fns += (fns.empty() ? "" : " | ") + fn;
            rules += fn + " ::= " + gbnf_lit(f["name"].get<std::string>() + ">\n") + " " + param + "*\n";
            const ojson* params = params_of(*tools[i]);
            std::string alts;
            if (params && params->contains("properties") && (*params)["properties"].is_object())
                for (auto it = (*params)["properties"].begin(); it != (*params)["properties"].end(); ++it) {
                    const ojson* ps = it.value().is_object() ? &it.value() : nullptr;
                    const std::string v = typed_value(ps, "xml-text", enum_alternatives(ps, gbnf_lit), "json-object",
                        "json-array", "( \"true\" | \"false\" | \"True\" | \"False\" )", "( \"null\" | \"None\" )",
                        "xml-text");
                    alts += (alts.empty() ? "" : " | ") + gbnf_lit(it.key() + ">\n") + " " + v;
                }
            if (alts.empty()) alts = "[^>\\n]+ \">\\n\" xml-text";   // no declared parameters: any name
            rules += param + " ::= \"<parameter=\" ( " + alts + " ) " + gbnf_lit("\n</parameter>\n") + "\n";
        }
        g.gbnf = "root ::= ws ws " + gbnf_lit("<tool_call>\n<function=") + " ( " + fns + " ) " +
                 gbnf_lit("</function>\n</tool_call>") + "\n" + rules +
                 qwen_xml_text_rules() + kJsonRules;
        if (reasoning_opened(chat)) { g.gate_opener = "<think>"; g.gate_closer = "</think>"; g.gate_start_inside = true; }
        return g;
    }

protected:
    // Whether the generation prompt leaves a reasoning block open, so the reply
    // starts inside it (parse and the grammar gate both ask).
    virtual bool reasoning_opened(const ToolChat& chat) const {
        return chat.add_generation_prompt &&
               (p_.thinking_default_on ? chat.enable_thinking != false : chat.enable_thinking == true);
    }

private:
    Params p_;
};

// ── Qwen4 ────────────────────────────────────────────────────────────────────
// Qwen4-35B-A3B's template (sha 50383841da44f207) keeps Qwen 3.5's call body —
// so parse and grammar are QwenXml's — but not its turn structure:
//   - every prompt opens with a system turn "Reasoning effort is set to E."
//     (E: xhigh, high — the default —, low or off), the tools block after it;
//     a client system message is a turn of its own, never merged in;
//   - an assistant turn is "<think>R</think>C" + calls, no newlines, calls
//     back to back; R is kept on every turn unless preserve_thinking is false
//     (then only on and after the last user turn);
//   - a tool result is its own "tool" turn; a run of them is sorted into the
//     order of the preceding assistant's calls when every tool_call_id names
//     one of them, else left as sent;
//   - the generation prompt is "<|im_start|>assistant\n<think>", closed at
//     once ("</think>") when the effort is off.
class Qwen4ToolFormat : public QwenXmlToolFormat {
public:
    Qwen4ToolFormat()
        : QwenXmlToolFormat({true, Preserve::DefaultOn, true, false, true, false}) {}

    // The template's effort: enable_thinking and reasoning_effort combined,
    // refused where the template raises.
    static std::string effort_of(const ToolChat& chat) {
        const auto& e = chat.reasoning_effort;
        if (e && *e != "xhigh" && *e != "high" && *e != "low" && *e != "off")
            refuse("reasoning_effort", "\"xhigh\", \"high\", \"low\" or \"off\"", "\"" + *e + "\"");
        if (chat.enable_thinking == false) {
            if (e && *e != "off")
                refuse("reasoning_effort", "\"off\" or absent when enable_thinking is false", "\"" + *e + "\"");
            return "off";
        }
        if (chat.enable_thinking == true && e && *e == "off")
            refuse("reasoning_effort", "not \"off\" when enable_thinking is true", "\"off\"");
        return e ? *e : "high";
    }

    std::string render(const ToolChat& chat) const override {
        check_chat(chat, /*system_anywhere=*/true);
        const std::string effort = effort_of(chat);
        std::string out = "<|im_start|>system\nReasoning effort is set to " + effort + ".";
        if (chat.declare_tools) {
            out += "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
            for (const ojson& t : chat.tools) {
                if (t.value("type", ojson()) == "function") out += py_dumps(t);
                else out += py_dumps(ojson{{"type", "function"}, {"function", t["function"]}});
                out += "\n";
            }
            out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                   "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
                   "</parameter>\n</function>\n</tool_call>";
        }
        out += "<|im_end|>\n";

        const std::vector<const ToolTurn*> msgs = ordered(chat.messages);
        const bool preserve = chat.preserve_thinking != false;
        size_t last_user = 0;
        bool any_user = false;
        for (size_t i = 0; i < msgs.size(); ++i)
            if (msgs[i]->role == "user") { last_user = i; any_user = true; }
        for (size_t i = 0; i < msgs.size(); ++i) {
            const ToolTurn& m = *msgs[i];
            if (m.role == "system" || m.role == "user") {
                out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
            } else if (m.role == "assistant") {
                std::string reasoning;
                if ((preserve || !any_user || i >= last_user) && m.reasoning) reasoning = py_strip(*m.reasoning);
                out += "<|im_start|>assistant\n<think>" + reasoning + "</think>" + py_strip(m.content);
                for (const ToolCall& c : m.tool_calls) {
                    out += "<tool_call>\n<function=" + c.name + ">\n";
                    for (auto it = c.arguments.begin(); it != c.arguments.end(); ++it) {
                        const ojson& v = it.value();
                        out += "<parameter=" + it.key() + ">\n" +
                               (v.is_string() ? v.get<std::string>() : py_dumps(v)) + "\n</parameter>\n";
                    }
                    out += "</function>\n</tool_call>";
                }
                out += "<|im_end|>\n";
            } else {   // tool (check_chat admits nothing else)
                out += "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n";
            }
        }
        if (chat.add_generation_prompt)
            out += effort == "off" ? "<|im_start|>assistant\n<think></think>" : "<|im_start|>assistant\n<think>";
        return out;
    }

protected:
    bool reasoning_opened(const ToolChat& chat) const override {
        return chat.add_generation_prompt && effort_of(chat) != "off";
    }

private:
    // The template's tool-result ordering: each run of tool messages is sorted
    // (stably) by the position of its tool_call_id among the ids of the most
    // recent assistant's calls — unless one of them names no such call, when
    // the run stays as sent. An empty id counts as absent.
    static std::vector<const ToolTurn*> ordered(const std::vector<ToolTurn>& in) {
        std::vector<const ToolTurn*> out;
        std::vector<std::string> call_ids;
        std::vector<std::pair<size_t, const ToolTurn*>> pending;
        bool unresolved = false;
        auto flush = [&]() {
            if (!unresolved)
                std::stable_sort(pending.begin(), pending.end(),
                                 [](const auto& a, const auto& b) { return a.first < b.first; });
            for (const auto& p : pending) out.push_back(p.second);
            pending.clear();
            unresolved = false;
        };
        for (const ToolTurn& m : in) {
            if (m.role != "tool") {
                flush();
                if (m.role == "assistant") {
                    call_ids.clear();
                    for (const ToolCall& c : m.tool_calls)
                        if (!c.id.empty()) call_ids.push_back(c.id);
                }
                out.push_back(&m);
                continue;
            }
            size_t pos = call_ids.size();
            if (!m.tool_call_id.empty())
                for (size_t k = 0; k < call_ids.size(); ++k)
                    if (call_ids[k] == m.tool_call_id) { pos = k; break; }
            if (pos == call_ids.size()) unresolved = true;
            pending.emplace_back(pos, &m);
        }
        flush();
        return out;
    }
};

// ── Gemma4 ───────────────────────────────────────────────────────────────────

const std::string kQ = "<|\"|>";   // Gemma 4's string delimiter token

class Gemma4ToolFormat : public ToolFormat {
public:
    struct Params {
        // 26B-A4B's template filters the schema's own key names ("type",
        // "description", …) out of EVERY properties map — a parameter with one
        // of those names vanishes, so it is refused. 12B's filters only where
        // an object without "properties" is read as its own property map.
        bool filter_every_properties_map;
        // Whether a model turn whose tool results were spliced in ends with
        // <turn|> when its content is non-empty as SENT (26B) or as RENDERED
        // after strip_thinking (12B).
        bool turn_end_on_rendered_content;
    };
    explicit Gemma4ToolFormat(Params p) : p_(p) {}
    StreamMarks stream_marks() const override {
        return {"<|tool_call>", {"<|channel>thought", "<channel|>", "<turn|>", "<|tool_response>"}};
    }
    ToolDialect dialect() const override { return ToolDialect::Gemma4; }
    const char* call_opener() const override { return "<|tool_call>"; }
    std::vector<std::string> extra_stops() const override { return {"<|tool_response>"}; }
    const char* system_turn_end() const override { return "<turn|>\n"; }

    std::string render(const ToolChat& chat) const override {
        check_chat(chat);
        refuse_kwarg_absent_from_template(chat.preserve_thinking, "preserve_thinking");
        refuse_kwarg_absent_from_template(chat.reasoning_effort, "reasoning_effort");
        const bool think = chat.enable_thinking == true;

        std::string out;
        size_t first = 0;
        if (think || chat.declare_tools || chat.messages[0].role == "system") {
            out = "<|turn>system\n";
            if (think) out += "<|think|>\n";
            if (chat.messages[0].role == "system") { out += py_strip(chat.messages[0].content); first = 1; }
            if (chat.declare_tools)
                for (size_t i = 0; i < chat.tools.size(); ++i)
                    out += "<|tool>" + py_strip(declaration(chat.tools[i], "tools[" + std::to_string(i) + "]")) +
                           "<tool|>";
            out += "<turn|>\n";
        }

        std::vector<const ToolTurn*> loop;
        for (size_t i = first; i < chat.messages.size(); ++i) loop.push_back(&chat.messages[i]);
        long last_user = -1;
        for (size_t i = 0; i < loop.size(); ++i) if (loop[i]->role == "user") last_user = static_cast<long>(i);

        std::string prev_type = "tool";
        for (size_t i = 0; i < loop.size(); ++i) {
            const ToolTurn& m = *loop[i];
            if (m.role == "tool") continue;
            prev_type.clear();
            const std::string role = m.role == "assistant" ? "model" : m.role;
            std::string prev_role;
            for (size_t j = i; j-- > 0;)
                if (loop[j]->role != "tool") { prev_role = loop[j]->role; break; }
            if (!(role == "model" && prev_role == "assistant")) out += "<|turn>" + role + "\n";
            if (m.reasoning && !m.reasoning->empty() && static_cast<long>(i) > last_user && !m.tool_calls.empty())
                out += "<|channel>thought\n" + *m.reasoning + "\n<channel|>";
            for (const ToolCall& c : m.tool_calls) {
                out += "<|tool_call>call:" + c.name + "{";
                bool first_arg = true;
                for (const auto& [k, v] : dictsort(c.arguments)) {
                    if (!first_arg) out += ",";
                    first_arg = false;
                    out += k + ":" + argument(*v, false, "tool_calls[].function.arguments." + k);
                }
                out += "}<tool_call|>";
                prev_type = "tool_call";
            }
            bool spliced = false;
            if (!m.tool_calls.empty()) {
                for (size_t k = i + 1; k < loop.size() && loop[k]->role == "tool"; ++k) {
                    std::string name = "unknown";
                    for (const ToolCall& c : m.tool_calls)
                        if (c.id == loop[k]->tool_call_id) name = c.name;
                    out += "<|tool_response>response:" + name + "{value:" + argument(ojson(loop[k]->content), false, "content") +
                           "}<tool_response|>";
                    spliced = true;
                    prev_type = "tool_response";
                }
            }
            const std::string rendered = role == "model" ? strip_thinking(m.content) : py_strip(m.content);
            out += rendered;
            const bool has_content = p_.turn_end_on_rendered_content ? !py_strip(rendered).empty()
                                                                     : !m.content.empty();
            if (prev_type == "tool_call" && !spliced) out += "<|tool_response>";
            else if (!(spliced && !has_content)) out += "<turn|>\n";
        }
        if (chat.add_generation_prompt && prev_type != "tool_response" && prev_type != "tool_call") {
            out += "<|turn>model\n";
            if (!think) out += "<|channel>thought\n<channel|>";
        }
        return out;
    }

    // [<|channel>thought…<channel|>] text <|tool_call>call:N{k:v,…}<tool_call|>…
    ParsedReply parse(const std::string& text, const ToolChat& chat) const override {
        ParsedReply r;
        size_t pos = skip_ws(text, 0);
        while (at(text, pos, "<|channel>")) {   // the model's own thought channel(s)
            const size_t close = text.find("<channel|>", pos);
            const size_t call = text.find("<|tool_call>", pos);
            const size_t end = close != std::string::npos && (call == std::string::npos || close < call)
                                   ? close : (call == std::string::npos ? text.size() : call);
            std::string block = text.substr(pos + 10, end - pos - 10);
            if (at(block, 0, "thought")) block.erase(0, 7);
            const std::string t = py_strip(block);
            if (!t.empty()) r.reasoning += (r.reasoning.empty() ? "" : "\n") + t;
            pos = end == close ? skip_ws(text, close + 10) : end;
        }
        const size_t first = text.find("<|tool_call>", pos);
        // Content keeps no channel framing (a stray <channel|> or an empty
        // thought block the model appends — what ChannelFilter strips).
        r.content = py_strip(ChannelFilter::strip(
            text.substr(pos, first == std::string::npos ? std::string::npos : first - pos)));
        if (first == std::string::npos) return r;
        parse_calls(text, first, "<|tool_call>", {"<|tool_response>", "<turn|>"}, r, chat,
                    [](const std::string& s, size_t at_pos, const std::string& where, ParsedCall& c) {
            size_t p = at_pos + 12;
            if (!at(s, p, "call:")) bad_call(where, "call:NAME{...} after <|tool_call>", snippet(s, p));
            const size_t brace = s.find('{', p + 5);
            if (brace == std::string::npos)
                bad_call(where, "call:NAME{...}", "no '{', " + snippet(s, p));
            c.name = s.substr(p + 5, brace - p - 5);
            p = brace;
            c.arguments = gemma_value(s, p, where + ".arguments");
            if (!c.arguments.is_object()) bad_call(where + ".arguments", "an object", c.arguments.dump());
            p = skip_ws(s, p);
            if (!at(s, p, "<tool_call|>")) bad_call(where, "<tool_call|> after the arguments", snippet(s, p));
            return p + 12;
        });
        return r;
    }

    // root: one <|tool_call> of one tool; keys from its schema, values in
    // Gemma's notation, typed by it.
    ToolGrammar grammar(const ToolChat& chat, const std::string* only_tool) const override {
        ToolGrammar g;
        std::string fns, rules;
        const auto tools = grammar_tools(chat, only_tool);
        for (size_t i = 0; i < tools.size(); ++i) {
            const ojson& f = (*tools[i])["function"];
            const std::string fn = "g-fn-" + std::to_string(i), kv = "g-kv-" + std::to_string(i);
            fns += (fns.empty() ? "" : " | ") + fn;
            rules += fn + " ::= " + gbnf_lit(f["name"].get<std::string>() + "{") + " ( " + kv + " ( \",\" " + kv +
                     " )* )? \"}\"\n";
            const ojson* params = params_of(*tools[i]);
            std::string alts;
            if (params && params->contains("properties") && (*params)["properties"].is_object())
                for (auto it = (*params)["properties"].begin(); it != (*params)["properties"].end(); ++it) {
                    const ojson* ps = it.value().is_object() ? &it.value() : nullptr;
                    const std::string en = enum_alternatives(ps, gbnf_lit);
                    const std::string v = typed_value(ps, "g-string", en.empty() ? "" : gbnf_lit(kQ) + " " + en + " " + gbnf_lit(kQ),
                        "g-obj", "g-arr", "( \"true\" | \"false\" )", "( \"null\" | \"None\" )", "g-value");
                    alts += (alts.empty() ? "" : " | ") + gbnf_lit(it.key() + ":") + " " + v;
                }
            if (alts.empty()) alts = "g-key \":\" g-value";   // no declared parameters: any key
            rules += kv + " ::= " + alts + "\n";
        }
        g.gbnf = "root ::= ws ws " + gbnf_lit("<|tool_call>call:") + " ( " + fns + " ) " + gbnf_lit("<tool_call|>") + "\n" +
                 rules +
                 "g-value ::= g-string | json-number | \"true\" | \"false\" | \"null\" | g-obj | g-arr\n"
                 "g-string ::= " + gbnf_lit(kQ) + " g-text " + gbnf_lit(kQ) + "\n"
                 // Free text until <|"|>: no prefix of the delimiter, then it.
                 "g-text ::= ( [^<] | \"<\" [^|<] | \"<|\" [^\"<] | \"<|\\\"\" [^|<] | \"<|\\\"|\" [^><] )*\n"
                 "g-obj ::= \"{\" ( g-key \":\" g-value ( \",\" g-key \":\" g-value )* )? \"}\"\n"
                 "g-key ::= [^:{}<,]+\n"
                 "g-arr ::= \"[\" ( g-value ( \",\" g-value )* )? \"]\"\n" + kJsonRules;
        if (chat.enable_thinking == true) { g.gate_opener = "<|channel>"; g.gate_closer = "<channel|>"; }
        return g;
    }

private:
    // One value in Gemma 4's argument notation, advancing `p`: <|"|>string<|"|>,
    // {key:value,…} (keys bare, or in <|"|> as the declarations write them),
    // [value,…], true/false, null (None, as the history renders it), a JSON
    // number.
    static ojson gemma_value(const std::string& s, size_t& p, const std::string& field) {
        p = skip_ws(s, p);
        if (at(s, p, kQ)) {
            const size_t close = s.find(kQ, p + kQ.size());
            if (close == std::string::npos)
                bad_call(field, "a string closed by <|\"|>", "unterminated, " + snippet(s, p));
            const std::string v = s.substr(p + kQ.size(), close - p - kQ.size());
            p = close + kQ.size();
            return v;
        }
        if (at(s, p, "{")) {
            ojson obj = ojson::object();
            p = skip_ws(s, p + 1);
            if (at(s, p, "}")) { ++p; return obj; }
            while (true) {
                p = skip_ws(s, p);
                std::string key;
                if (at(s, p, kQ)) {
                    const size_t close = s.find(kQ, p + kQ.size());
                    if (close == std::string::npos) bad_call(field, "a key closed by <|\"|>", snippet(s, p));
                    key = s.substr(p + kQ.size(), close - p - kQ.size());
                    p = close + kQ.size();
                } else {
                    const size_t colon = s.find_first_of(":}", p);
                    if (colon == std::string::npos || s[colon] != ':')
                        bad_call(field, "key:value", snippet(s, p));
                    key = py_strip(s.substr(p, colon - p));
                    p = colon;
                }
                p = skip_ws(s, p);
                if (!at(s, p, ":")) bad_call(field + "." + key, "':' after the key", snippet(s, p));
                ++p;
                if (obj.contains(key)) bad_call(field + "." + key, "each key once", "a second value");
                obj[key] = gemma_value(s, p, field + "." + key);
                p = skip_ws(s, p);
                if (at(s, p, ",")) { ++p; continue; }
                if (at(s, p, "}")) { ++p; return obj; }
                bad_call(field, "',' or '}'", snippet(s, p));
            }
        }
        if (at(s, p, "[")) {
            ojson arr = ojson::array();
            p = skip_ws(s, p + 1);
            if (at(s, p, "]")) { ++p; return arr; }
            while (true) {
                arr.push_back(gemma_value(s, p, field + "[" + std::to_string(arr.size()) + "]"));
                p = skip_ws(s, p);
                if (at(s, p, ",")) { ++p; continue; }
                if (at(s, p, "]")) { ++p; return arr; }
                bad_call(field, "',' or ']'", snippet(s, p));
            }
        }
        for (const auto& [lit, val] : {std::pair<const char*, ojson>{"true", true}, {"false", false},
                                       {"null", nullptr}, {"None", nullptr}})
            if (at(s, p, lit)) { p += std::string(lit).size(); return val; }
        size_t e = p;
        if (e < s.size() && s[e] == '-') ++e;
        while (e < s.size() && (std::isdigit(static_cast<unsigned char>(s[e])) || s[e] == '.' || s[e] == 'e' ||
                                s[e] == 'E' || s[e] == '+' || s[e] == '-'))
            ++e;
        const ojson num = e > p ? ojson::parse(s.substr(p, e - p), nullptr, false) : ojson(ojson::value_t::discarded);
        if (num.is_discarded() || !num.is_number())
            bad_call(field, "a value (<|\"|>string<|\"|>, number, true, false, null, {...} or [...])", snippet(s, p));
        p = e;
        return num;
    }

    // The template's strip_thinking macro: drop every <|channel>…<channel|>
    // span, then trim.
    static std::string strip_thinking(const std::string& text) {
        std::string result;
        size_t pos = 0;
        while (true) {
            const size_t end = text.find("<channel|>", pos);
            const std::string part = text.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
            const size_t open = part.find("<|channel>");
            result += open == std::string::npos ? part : part.substr(0, open);
            if (end == std::string::npos) break;
            pos = end + 10;
        }
        return py_strip(result);
    }

    // format_argument: strings in <|"|>, booleans lower-case, keys sorted.
    static std::string argument(const ojson& v, bool escape_keys, const std::string& field) {
        if (v.is_string()) return kQ + v.get<std::string>() + kQ;
        if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
        if (v.is_object()) {
            std::string s = "{";
            bool first = true;
            for (const auto& [k, val] : dictsort(v)) {
                if (!first) s += ",";
                first = false;
                s += (escape_keys ? kQ + k + kQ : k) + ":" + argument(*val, escape_keys, field + "." + k);
            }
            return s + "}";
        }
        if (v.is_array()) {
            std::string s = "[";
            for (size_t i = 0; i < v.size(); ++i) {
                if (i) s += ",";
                s += argument(v[i], escape_keys, field + "[" + std::to_string(i) + "]");
            }
            return s + "]";
        }
        return py_str(v, field);
    }

    static std::string type_upper(const ojson& schema, const std::string& field) {
        if (!schema.is_object() || !schema.contains("type") || schema["type"].is_null()) return "";
        if (!schema["type"].is_string())
            refuse(field + ".type", "a string (a type list is not rendered by this template)",
                   schema["type"].type_name());
        return ascii_upper(schema["type"].get<std::string>());
    }

    static std::string required_list(const ojson& req, const std::string& field) {
        if (!req.is_array()) refuse(field, "an array of names", req.type_name());
        std::string s;
        for (size_t i = 0; i < req.size(); ++i) {
            if (i) s += ",";
            s += kQ + py_str(req[i], field + "[" + std::to_string(i) + "]") + kQ;
        }
        return s;
    }

    // format_parameters. `filter`: drop the schema's own key names; `refuse_filtered`:
    // a real property map would lose a parameter that way — refuse instead.
    std::string parameters(const ojson& props, bool filter, bool refuse_filtered, const std::string& field) const {
        static const char* kStandard[] = {"description", "type", "properties", "required", "nullable"};
        std::string out;
        bool found_first = false;
        for (const auto& [key, vp] : dictsort(props)) {
            const ojson& value = *vp;
            if (filter && std::find(std::begin(kStandard), std::end(kStandard), key) != std::end(kStandard)) {
                if (refuse_filtered)
                    refuse(field + "." + key, "a parameter name other than description, type, properties, "
                           "required or nullable (this checkpoint's template drops it)", "\"" + key + "\"");
                continue;
            }
            const std::string at = field + "." + key;
            if (!value.is_object()) refuse(at, "a schema object", value.type_name());
            bool add_comma = false;
            const auto comma = [&] { if (add_comma) out += ","; else add_comma = true; };
            if (found_first) out += ",";
            found_first = true;
            out += key + ":{";
            if (truthy(value, "description")) {
                out += "description:" + kQ + py_str(value["description"], at + ".description") + kQ;
                add_comma = true;
            }
            const std::string type = type_upper(value, at);
            if (type == "STRING") {
                if (truthy(value, "enum")) { comma(); out += "enum:" + argument(value["enum"], true, at + ".enum"); }
            } else if (type == "ARRAY") {
                if (value.contains("items") && value["items"].is_object() && !value["items"].empty()) {
                    const ojson& items = value["items"];
                    comma();
                    out += "items:{";
                    bool ff = false;
                    for (const auto& [ik, ivp] : dictsort(items)) {
                        const ojson& iv = *ivp;
                        if (iv.is_null()) continue;
                        if (ff) out += ",";
                        ff = true;
                        if (ik == "properties") {
                            out += "properties:{";
                            if (iv.is_object())
                                out += parameters(iv, p_.filter_every_properties_map, p_.filter_every_properties_map,
                                                  at + ".items.properties");
                            out += "}";
                        } else if (ik == "required") {
                            out += "required:[" + required_list(iv, at + ".items.required") + "]";
                        } else if (ik == "type") {
                            if (!iv.is_string())
                                refuse(at + ".items.type", "a string (a type list is not rendered by this template)",
                                       iv.type_name());
                            out += "type:" + argument(ojson(ascii_upper(iv.get<std::string>())), true, at + ".items.type");
                        } else {
                            out += ik + ":" + argument(iv, true, at + ".items." + ik);
                        }
                    }
                    out += "}";
                }
            }
            if (truthy(value, "nullable")) { comma(); out += "nullable:true"; }
            if (type == "OBJECT") {
                if (value.contains("properties") && value["properties"].is_object()) {
                    comma();
                    out += "properties:{" + parameters(value["properties"], p_.filter_every_properties_map,
                                                       p_.filter_every_properties_map, at + ".properties") + "}";
                } else {
                    // An object without "properties": the template reads the
                    // schema's own keys as its properties, minus the standard ones.
                    comma();
                    out += "properties:{" + parameters(value, true, false, at) + "}";
                }
                if (truthy(value, "required")) {
                    comma();
                    out += "required:[" + required_list(value["required"], at + ".required") + "]";
                }
            }
            comma();
            out += "type:" + kQ + type + kQ + "}";
        }
        return out;
    }

    // JSON Schema's nullable spelling, `"type": [T, "null"]` (Qwen Code 0.29.4
    // sends it for read_file's offset/limit/pages), rewritten to the OpenAPI
    // spelling this template has a field for: `"type": T, "nullable": true`.
    // The reference template would upper-case the list's Python repr instead
    // ("['INTEGER', 'NULL']"); this renders what the schema means. Any other
    // type list (two non-null types) is left as is and type_upper refuses it.
    static ojson nullable_type_lists(const ojson& schema) {
        if (schema.is_array()) {
            ojson out = ojson::array();
            for (const auto& v : schema) out.push_back(nullable_type_lists(v));
            return out;
        }
        if (!schema.is_object()) return schema;
        ojson out = ojson::object();
        for (auto it = schema.begin(); it != schema.end(); ++it) out[it.key()] = nullable_type_lists(it.value());
        const auto t = schema.find("type");
        if (t != schema.end() && t->is_array() && t->size() == 2 && (*t)[0].is_string() && (*t)[1].is_string()) {
            const std::string a = (*t)[0].get<std::string>(), b = (*t)[1].get<std::string>();
            if ((a == "null") != (b == "null")) {
                out["type"] = a == "null" ? b : a;
                out["nullable"] = true;
            }
        }
        return out;
    }

    // format_function_declaration.
    std::string declaration(const ojson& tool, const std::string& at) const {
        const ojson& f = tool["function"];
        if (f.contains("response"))
            refuse(at + ".function.response", "absent (not an OpenAI tool field)", "present");
        std::string s = "declaration:" + f["name"].get<std::string>() + "{description:" + kQ;
        if (f.contains("description") && !f["description"].is_null())
            s += py_str(f["description"], at + ".function.description");
        s += kQ;
        if (truthy(f, "parameters")) {
            if (!f["parameters"].is_object())
                refuse(at + ".function.parameters", "an object", f["parameters"].type_name());
            const ojson params = nullable_type_lists(f["parameters"]);
            s += ",parameters:{";
            if (truthy(params, "properties")) {
                if (!params["properties"].is_object())
                    refuse(at + ".function.parameters.properties", "an object", params["properties"].type_name());
                s += "properties:{" + parameters(params["properties"], p_.filter_every_properties_map,
                                                 p_.filter_every_properties_map, at + ".function.parameters.properties") +
                     "},";
            }
            if (truthy(params, "required"))
                s += "required:[" + required_list(params["required"], at + ".function.parameters.required") + "],";
            if (truthy(params, "type"))
                s += "type:" + kQ + type_upper(params, at + ".function.parameters") + kQ + "}";
        }
        return s + "}";
    }

    Params p_;
};

// ── Atem: Muse Glimmer ───────────────────────────────────────────────────────
// A Muse turn is a list of messages, each with a recipient:
//   <|start|>assistant to=self<|message|>THINKING<|eom|>
//   <|start|>assistant to=commentary<|message|>TEXT WHILE IT WORKS<|eom|>
//   <|start|>assistant to=NAME<|message|><atem:function_calls>…</atem:function_calls><|eom|>
//   <|start|>assistant to=user<|message|>ANSWER<|eot|>
// <|eom|> ends a message, <|eot|> the turn. The generation prompt is
// "<|start|>assistant", so a reply starts with its first recipient — with tools
// or without: a chat without tools is rendered and read here too (plain_chats).

const std::string kStart = "<|start|>", kMessage = "<|message|>", kEom = "<|eom|>", kEot = "<|eot|>";
const std::string kAtemOpen = "<atem:function_calls>", kAtemClose = "</atem:function_calls>";
const std::string kInvokeOpen = "<atem:invoke name=\"", kInvokeClose = "</atem:invoke>";
const std::string kParamOpen = "<atem:parameter name=\"", kParamClose = "</atem:parameter>";

class MuseToolFormat : public ToolFormat {
public:
    StreamMarks stream_marks() const override { return {kAtemOpen, {kStart, kMessage, kEom, kEot}}; }
    ToolDialect dialect() const override { return ToolDialect::Atem; }
    const char* call_opener() const override { return kAtemOpen.c_str(); }
    const char* vocabulary_marker() const override { return kMessage.c_str(); }
    bool plain_chats() const override { return true; }
    std::vector<std::string> extra_stops() const override { return {}; }   // <|eot|> is a stop token of the GGUF
    const char* system_turn_end() const override { return kEot.c_str(); }

    // The number the template writes for each effort. Thinking cannot be
    // switched off in this format; enable_thinking false is served as "low".
    static std::string strength_of(const ToolChat& chat) {
        if (chat.enable_thinking == false && chat.reasoning_effort && *chat.reasoning_effort != "low")
            refuse("reasoning_effort", "\"low\" or absent when enable_thinking is false", "\"" + *chat.reasoning_effort + "\"");
        const std::string e = chat.enable_thinking == false ? "low" : chat.reasoning_effort.value_or("xhigh");
        if (e == "low")    return "8";
        if (e == "medium") return "32";
        if (e == "high")   return "256";
        if (e == "xhigh")  return "512";
        refuse("reasoning_effort", "\"low\", \"medium\", \"high\" or \"xhigh\"", "\"" + e + "\"");
    }

    std::string render(const ToolChat& chat) const override {
        check_chat(chat, /*system_anywhere=*/true);
        refuse_kwarg_absent_from_template(chat.preserve_thinking, "preserve_thinking");
        const std::string strength = strength_of(chat);
        const auto& msgs = chat.messages;

        // The system turn: parts joined by a blank line. A leading system
        // message is one of them, its "effort" renamed as the template does.
        std::string out = kStart + "system" + kMessage +
                          "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                          "Knowledge cutoff: 2026-02-28.";
        if (!chat.current_date.empty()) out += "\n\nCurrent date: " + chat.current_date + ".";
        size_t first = 0;
        std::string instructions;
        if (msgs[0].role == "system") {
            instructions = esc(msgs[0].content);
            for (const auto& [from, to] : {std::pair<const char*, const char*>{"Reasoning effort", "Reasoning strength"},
                                           {"Reasoning Effort", "Reasoning Strength"},
                                           {"reasoning effort", "reasoning strength"},
                                           {"REASONING EFFORT", "REASONING STRENGTH"}})
                replace_all(instructions, from, to);
            first = 1;
        }
        if (!instructions.empty()) out += "\n\n" + instructions;
        if (chat.declare_tools) out += "\n\n" + py_strip(tool_definitions(chat.tools));
        std::string lower = instructions;
        for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (lower.find("reasoning strength:") == std::string::npos)
            out += "\n\nReasoning strength: " + strength + ".";
        out += "\n\n" + recipients(chat) + kEot;

        for (size_t i = first; i < msgs.size(); ++i) {
            const ToolTurn& m = msgs[i];
            const std::string content = esc(m.content);
            if (m.role == "system" || m.role == "user") {
                out += kStart + m.role + kMessage + content + kEot;
            } else if (m.role == "tool") {
                std::string name;   // as the template looks it up: the last call with this id
                for (const ToolTurn& t : msgs)
                    for (const ToolCall& c : t.tool_calls)
                        if (c.id == m.tool_call_id) name = c.name;
                out += kStart + "tool " + esc_header(name) + kMessage + "<tool_output name=\"" + esc_attr(name) + "\">\n" +
                       content + "\n</tool_output>" + kEot;
            } else {
                const bool thought = m.reasoning && !m.reasoning->empty();
                if (thought) out += to("self") + esc(*m.reasoning) + kEom;
                if (!m.tool_calls.empty()) {
                    if (!content.empty()) out += to("commentary") + content + kEom;
                    const bool goes_on = i + 1 < msgs.size() && msgs[i + 1].role == m.role;
                    for (size_t k = 0; k < m.tool_calls.size(); ++k)
                        out += to(esc_header(m.tool_calls[k].name)) + call_text(m.tool_calls[k]) +
                               (k + 1 < m.tool_calls.size() || goes_on ? kEom : kEot);
                } else if (!content.empty() || !thought) {
                    out += to("user") + content + kEot;
                }
            }
        }
        if (chat.add_generation_prompt) out += kStart + "assistant";
        return out;
    }

    // " to=self<|message|>…<|eom|><|start|>assistant to=NAME<|message|>…". self is
    // reasoning, commentary and user are content, any other recipient is a tool.
    // Texts are kept as written, not trimmed: history then renders the reply back
    // to the tokens the model wrote. Several messages of one kind are joined by a
    // blank line.
    ParsedReply parse(const std::string& text, const ToolChat& chat) const override {
        ParsedReply r;
        const auto add = [](std::string& to, const std::string& part) {
            if (!part.empty()) to += (to.empty() ? "" : "\n\n") + part;
        };
        size_t pos = 0;   // at a header: what follows "<|start|>assistant"
        while (pos < text.size()) {
            const size_t bar = text.find(kMessage, pos);
            if (bar == std::string::npos) {
                // The header of a message still to come, or — the reply left the
                // format — plain text.
                if (!may_be_header(text.substr(pos))) add(r.content, text.substr(pos));
                break;
            }
            const std::string recipient = recipient_of(text.substr(pos, bar - pos));
            const size_t body = bar + kMessage.size();
            const size_t end = std::min({text.find(kEom, body), text.find(kEot, body), text.find(kStart, body), text.size()});
            const std::string part = text.substr(body, end - body);
            if (recipient == "self") add(r.reasoning, part);
            else if (recipient == "commentary" || recipient == "user") add(r.content, part);
            else parse_block(part, recipient, chat, r);

            pos = end;
            if (at(text, pos, kEom)) pos += kEom.size();
            else if (at(text, pos, kEot)) break;           // the turn is over
            pos = skip_ws(text, pos);
            if (!at(text, pos, kStart)) {
                if (pos < text.size()) add(r.content, text.substr(pos));   // text without a header
                break;
            }
            pos += kStart.size();
            const std::string role = "assistant";
            if (text.size() - pos <= role.size()) break;   // a header still being written
            if (!at(text, pos, role)) break;               // another speaker's turn is not this reply
            pos += role.size();
        }
        return r;
    }

    // One call, after the first message: that one is the model's thinking and
    // runs free up to its <|eom|> (the gate). A reply that thinks on, or answers
    // at once, breaks the choice and is refused by the server. With thinking off
    // there is no such message: the grammar starts at the call's header.
    ToolGrammar grammar(const ToolChat& chat, const std::string* only_tool) const override {
        ToolGrammar g;
        const bool thinks = chat.enable_thinking != false;
        std::string calls, rules;
        const auto tools = grammar_tools(chat, only_tool);
        for (size_t i = 0; i < tools.size(); ++i) {
            const ojson& f = (*tools[i])["function"];
            const std::string name = f["name"].get<std::string>(), n = std::to_string(i);
            calls += (calls.empty() ? "" : " | ") + std::string("a-fn-") + n;
            rules += "a-fn-" + n + " ::= " +
                     gbnf_lit(name + kMessage + kAtemOpen + "\n" + kInvokeOpen + name + "\">\n") + " a-param-" + n + "*\n";
            const ojson* params = params_of(*tools[i]);
            std::string alts;
            if (params && params->contains("properties") && (*params)["properties"].is_object())
                for (auto it = (*params)["properties"].begin(); it != (*params)["properties"].end(); ++it) {
                    const ojson* ps = it.value().is_object() ? &it.value() : nullptr;
                    const std::string v = typed_value(ps, "a-text", enum_alternatives(ps, gbnf_lit), "json-object",
                        "json-array", "( \"true\" | \"false\" )", "\"null\"", "a-text");
                    alts += (alts.empty() ? "" : " | ") + gbnf_lit(it.key() + "\">") + " " + v;
                }
            if (alts.empty()) alts = "[^>\\n\"]+ \"\\\">\" a-text";   // no declared parameters: any name
            rules += "a-param-" + n + " ::= " + gbnf_lit(kParamOpen) + " ( " + alts + " ) " + gbnf_lit(kParamClose + "\n") + "\n";
        }
        // Free text until </atem:parameter>: no prefix of the closer, then it.
        std::string text;
        for (size_t n = 0; n < kParamClose.size(); ++n)
            text += (n ? " | " : "") + (n ? gbnf_lit(kParamClose.substr(0, n)) + " " : std::string()) +
                    (n ? std::string("[^<") + kParamClose[n] + "]" : std::string("[^<]"));
        g.gbnf = "root ::= " + gbnf_lit((thinks ? kStart + "assistant" : std::string()) + " to=") + " ( " + calls + " ) " +
                 gbnf_lit(kInvokeClose + "\n" + kAtemClose) + "\n" + rules + "a-text ::= ( " + text + " )*\n" + kJsonRules;
        if (thinks) {
            g.gate_closer = kEom;
            g.gate_start_inside = true;
        }
        return g;
    }

private:
    static std::string to(const std::string& recipient) { return kStart + "assistant to=" + recipient + kMessage; }

    static void replace_all(std::string& s, const std::string& from, const std::string& to) {
        for (size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size()) s.replace(p, from.size(), to);
    }
    // The template's esc macros: text from the client cannot become structure.
    static std::string esc(std::string s) {
        replace_all(s, "<|", "< |");
        replace_all(s, "<image>", "< image>");
        replace_all(s, "<video>", "< video>");
        return s;
    }
    static std::string esc_header(const std::string& s) {
        std::string t = esc(s);
        std::replace(t.begin(), t.end(), '\r', ' ');
        std::replace(t.begin(), t.end(), '\n', ' ');
        return t;
    }
    static std::string esc_attr(const std::string& s) {
        std::string t = esc_header(s);
        replace_all(t, "&", "&amp;");
        replace_all(t, "\"", "&quot;");
        replace_all(t, "'", "&#39;");
        replace_all(t, "<", "&lt;");
        replace_all(t, ">", "&gt;");
        return t;
    }
    static std::string unescape_attr(std::string s) {
        replace_all(s, "&quot;", "\"");
        replace_all(s, "&#39;", "'");
        replace_all(s, "&lt;", "<");
        replace_all(s, "&gt;", ">");
        replace_all(s, "&amp;", "&");
        return s;
    }

    static std::string call_text(const ToolCall& c) {
        std::string s = kAtemOpen + "\n" + kInvokeOpen + esc_attr(c.name) + "\">\n";
        for (auto it = c.arguments.begin(); it != c.arguments.end(); ++it) {
            const ojson& v = it.value();
            const std::string text = v.is_boolean() || v.is_null() || v.is_object() || v.is_array()
                                         ? py_dumps(v)
                                         : py_str(v, "tool_calls[].function.arguments." + it.key());
            s += kParamOpen + esc_attr(it.key()) + "\">" + esc(text) + kParamClose + "\n";
        }
        return s + kInvokeClose + "\n" + kAtemClose;
    }

    static std::string function_line(const ojson& f) {
        std::string desc = truthy(f, "description") ? py_str(f["description"], "tools[].function.description") : "";
        std::string line = "\n{\"name\": " + esc(py_dumps(f["name"])) + ", \"description\": ";
        if (truthy(f, "defer_loading"))
            return line + esc(py_dumps(desc + " [deferred: use tool_search to load full schema]")) + ", \"defer_loading\": true}";
        std::string params = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
        if (truthy(f, "parameters")) {
            params = py_dumps(f["parameters"]);
            if (!f["parameters"].contains("additionalProperties")) {
                params.pop_back();
                params += ", \"additionalProperties\": false}";
            }
        }
        return line + esc(py_dumps(desc)) + ", \"parameters\": " + esc(params) + "}";
    }

    static std::string tool_definitions(const ojson& tools) {
        std::string s =
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
            "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
            "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
            "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n"
            "</atem:function_calls>\n\n"
            "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
            "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
            "parsed with regular expressions.\n"
            "Here are the functions available in JSONSchema format:\n"
            "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
        for (const ojson& t : tools) s += function_line(t["function"]);
        return s +
            "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call "
            "as its own message (one tool call per message) in consecutive messages, as shown below:\n"
            "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather "
            "than `example_tool_name_1.example_function_name_1`)\n\n"
            "to=example_tool_name_1.example_function_name_1\n\n"
            "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
            "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls>\n\n"
            "to=example_tool_name_2.example_function_name_2\n\n"
            "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
            "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n"
            "\"multiple\" lines\n</atem:parameter>\n"
            "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
            "</atem:invoke>\n</atem:function_calls>\n\n"
            "Tool Use Constraints:\n"
            "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them "
            "across separate messages in the same assistant turn, one per message.";
    }

    static std::string recipients(const ToolChat& chat) {
        std::string s =
            "Use the appropriate recipient for each message:\n\n"
            "- \"self\": private reasoning and tool planning.\n"
            "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including "
            "messages sent to the user before or between tool calls.\n";
        std::string tools;
        if (chat.declare_tools) {
            s += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
            tools = "\"" + esc_header("[func_name] (e.g., " + chat.tools[0]["function"]["name"].get<std::string>() + ")") + "\", ";
        }
        return s +
            "- \"user\": messages that end the assistant turn, such as a completed response or clarification question "
            "that waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
            "\n# Valid recipients: \"self\", \"commentary\", " + tools + "\"user\".";
    }

    // " to=NAME" → NAME; a header without one addresses the user.
    static std::string recipient_of(const std::string& header) {
        const std::string h = py_strip(header);
        return starts_with(h, "to=") ? py_strip(h.substr(3)) : "user";
    }
    // Whether `s`, the end of the text, can still grow into " to=NAME<|message|>".
    static bool may_be_header(const std::string& s) {
        const std::string h = s.substr(skip_ws(s, 0));
        if (h.size() <= 3) return starts_with("to=", h);
        return starts_with(h, "to=") && h.size() < 100 && h.find('\n') == std::string::npos;
    }

    // The template's examples are named "tool.function", and Muse sometimes writes
    // "glob.glob" for a plain "glob" (2026-12-30), then copies its mistake from the
    // history. Exactly that is put right: NAME.NAME, only NAME declared. Not where the
    // grammar fixes the names (allow_undeclared_calls off).
    static void put_right_doubled_name(ParsedCall& c, const ToolChat& chat) {
        const size_t half = c.name.size() / 2;
        if (!chat.allow_undeclared_calls || c.name.size() % 2 == 0 || c.name[half] != '.') return;
        const std::string once = c.name.substr(0, half);
        if (c.name.substr(half + 1) != once || tool_named(chat.tools, c.name) || !tool_named(chat.tools, once)) return;
        c.written_name = c.name;
        c.name = once;
    }

    // <atem:function_calls>\n<atem:invoke name="N">\n<atem:parameter name="K">V</atem:parameter>\n…
    // V is raw text, typed by the tool's schema; spaces count.
    static void parse_block(const std::string& s, const std::string& recipient, const ToolChat& chat, ParsedReply& r) {
        const auto where = [&] { return "tool_calls[" + std::to_string(r.calls.size()) + "]"; };
        size_t p = skip_ws(s, 0);
        if (!at(s, p, kAtemOpen))
            bad_call(where(), kAtemOpen + " in the message to \"" + recipient + "\"", p < s.size() ? snippet(s, p) : "nothing");
        p = skip_ws(s, p + kAtemOpen.size());
        const auto quoted = [&](size_t& q, const std::string& opener, const std::string& what) {
            const size_t from = q + opener.size(), close = s.find("\">", from);
            if (close == std::string::npos) bad_call(where(), what + " closed by '\">'", "unterminated, " + snippet(s, q));
            q = close + 2;
            return unescape_attr(s.substr(from, close - from));
        };
        do {
            const std::string w = where();
            if (!at(s, p, kInvokeOpen)) bad_call(w, kInvokeOpen + "NAME\">", p < s.size() ? snippet(s, p) : "the end");
            ParsedCall c;
            c.name = quoted(p, kInvokeOpen, "a name");
            put_right_doubled_name(c, chat);   // before its schema is looked up
            c.arguments = ojson::object();
            const ojson* tool = tool_named(chat.tools, c.name);
            const ojson* params = tool ? params_of(*tool) : nullptr;
            p = skip_ws(s, p);
            while (at(s, p, kParamOpen)) {
                const std::string key = quoted(p, kParamOpen, "a parameter name");
                const std::string field = w + ".arguments." + key;
                const size_t close = value_end(s, p, kParamClose, kParamOpen, kInvokeClose);
                if (close == std::string::npos)
                    bad_call(field, "a value closed by " + kParamClose, "unterminated, " + snippet(s, p));
                if (c.arguments.contains(key)) bad_call(field, "each parameter once", "a second value");
                c.arguments[key] = type_xml_value(s.substr(p, close - p), property_schema(params, key), field);
                p = skip_ws(s, close + kParamClose.size());
            }
            if (!at(s, p, kInvokeClose))
                bad_call(w, kParamOpen + "...\"> or " + kInvokeClose, p < s.size() ? snippet(s, p) : "the end");
            p = skip_ws(s, p + kInvokeClose.size());
            keep_call(std::move(c), w, chat, r);
        } while (at(s, p, kInvokeOpen));
        const std::string after = "after tool_calls[" + std::to_string(r.calls.size() - 1) + "]";
        if (!at(s, p, kAtemClose)) bad_call(after, kAtemClose, p < s.size() ? snippet(s, p) : "the end");
        p = skip_ws(s, p + kAtemClose.size());
        if (p != s.size()) bad_call(after, "the end of the message", snippet(s, p));
    }
};

// ── The measured templates ───────────────────────────────────────────────────
// One row per template whose renderings are captured in
// tests/fixtures/chat_tools/<sha16>/ and gated byte for byte (G1).

struct Measured {
    const char*       sha16;
    const ToolFormat* format;
};

const std::vector<Measured>& measured() {
    using H = HermesJsonToolFormat;
    using X = QwenXmlToolFormat;
    using G = Gemma4ToolFormat;
    static const H qwen3_06b(H::ToolResponseTest::Contains);
    static const H qwen3_17b(H::ToolResponseTest::StartsAndEnds);
    //                       think on  preserve                effort split  json   blank
    //                                                                       scalars system
    static const X qwen35   ({false,   X::Preserve::Absent,     false, true,  false, true});
    static const X qwen36   ({true,    X::Preserve::DefaultOff, false, true,  false, false});
    static const X qwen38_9b({true,    X::Preserve::Absent,     false, true,  false, true});
    static const X qwen38_27({true,    X::Preserve::DefaultOn,  true,  false, true,  false});
    static const Qwen4ToolFormat qwen4;
    static const G gemma4_26b({/*filter_every_properties_map=*/true,  /*turn_end_on_rendered_content=*/false});
    static const G gemma4_12b({/*filter_every_properties_map=*/false, /*turn_end_on_rendered_content=*/true});
    static const MuseToolFormat muse;
    static const std::vector<Measured> rows = {
        {"57f1fd00f0013a2b", &qwen3_06b},   // Qwen3-0.6B
        {"8428c815ac94d820", &qwen3_17b},   // Qwen3-1.7B
        {"7f0e529032c25183", &qwen35},      // Qwen3.5-0.8B, Qwen3.5-9B
        {"55d4931433fe502b", &qwen36},      // Qwen3.6-27B, Qwen3.6-35B-A3B (Unsloth template)
        {"a4aee8afcf2e0711", &qwen38_9b},   // Qwen3.8-9B
        {"12827f24b742ea4e", &qwen38_27},   // Qwen3.8-27B (Unsloth template)
        {"50383841da44f207", &qwen4},       // Qwen4-35B-A3B (Unsloth template)
        {"85a08664d16d8f3b", &gemma4_26b},  // Gemma 4 26B-A4B-it
        {"36e3a42e5cf14cd0", &gemma4_12b},  // Gemma 4 12B-it
        {"ea996e9c9830d740", &muse},        // Muse Glimmer 1.5 30B
    };
    return rows;
}

}  // namespace

const char* to_string(ToolDialect d) {
    switch (d) {
    case ToolDialect::HermesJson: return "hermes-json";
    case ToolDialect::QwenXml:    return "qwen-xml";
    case ToolDialect::Gemma4:     return "gemma4";
    case ToolDialect::Atem:       return "atem";
    }
    return "?";
}

std::string template_sha16(const std::string& chat_template) {
    unsigned char md[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(chat_template.data(), static_cast<CC_LONG>(chat_template.size()), md);
    static const char* hex = "0123456789abcdef";
    std::string out;
    for (int i = 0; i < 8; ++i) {
        out += hex[md[i] >> 4];
        out += hex[md[i] & 15];
    }
    return out;
}

const ToolFormat* lookup_tool_format(const std::string& sha16) {
    for (const Measured& m : measured())
        if (sha16 == m.sha16) return m.format;
    return nullptr;
}

std::vector<std::string> measured_tool_templates() {
    std::vector<std::string> out;
    for (const Measured& m : measured()) out.push_back(m.sha16);
    return out;
}

}  // namespace qinf::tools
