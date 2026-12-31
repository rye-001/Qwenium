#pragma once

#include <optional>
#include <string>
#include <vector>

struct ChatMessage {
    std::string role;
    std::string content;
    // An assistant turn's reasoning (OpenAI reasoning_content), when the client
    // sent it back. Only a template that re-renders past reasoning reads it
    // (Qwen4); the others ignore it, as their trained formats drop it.
    std::optional<std::string> reasoning = std::nullopt;
};

// Abstract chat-template renderer.  Each model recipe provides a concrete
// subclass registered alongside its ForwardPass factory.
//
// render()         — format `history` into the prompt string the model
//                   expects.  If `add_assistant_prompt` is true, append the
//                   open-ended assistant turn header so the model samples
//                   directly into the response.
//
//   enable_thinking — cross-family knob controlling whether the model emits
//                   a reasoning block before its user-facing answer.  It is
//                   one shared concept, rendered in each family's own dialect:
//                     · Qwen   — thinking defaults ON; when OFF, the empty
//                                ChatML reasoning block "<think>\n\n</think>"
//                                is injected after the assistant header (the
//                                hard signal Qwen3 is trained on; the literal
//                                "/no_think" text is NOT obeyed on its own).
//                     · Gemma 4 — thinking defaults OFF; when OFF, the empty
//                                thought-channel marker is emitted.
//                     · Gemma 3 — no reasoning channel exists; the knob
//                                is structurally inert and ignored.
//                   `std::nullopt` selects the family default.  The Qwen
//                   "/no_think" soft-switch is a Qwen-only *input convention*
//                   that resolves nullopt → false; it is not part of this
//                   cross-family contract and lives inside QwenChatTemplate.
//
// turn_end_suffix() — the string to append after each assistant generation
//                   turn (e.g. "<|im_end|>\n" for ChatML,
//                   "<end_of_turn>\n" for Gemma).
class ChatTemplate {
public:
    virtual ~ChatTemplate() = default;

    virtual std::string render(const std::vector<ChatMessage>& history,
                               bool add_assistant_prompt,
                               std::optional<bool> enable_thinking = std::nullopt) const = 0;

    virtual std::string turn_end_suffix() const = 0;
    // True when render()'s generation prompt itself opens the reasoning block
    // (Qwen4's ends in "<think>"), so the reply starts INSIDE it: its text up
    // to the first "</think>" is reasoning, the rest the answer. False for
    // every template whose model opens the block itself.
    virtual bool opens_reasoning(std::optional<bool> /*enable_thinking*/) const { return false; }

    // True when a conversation goes on by appending the rendered next user turn
    // to what is already read, as the terminal chat does. False for a format
    // whose every render opens with its own system turn and whose replies must
    // be parsed (Muse): only the server, which renders the whole history, talks it.
    virtual bool appends_turns() const { return true; }
};

// ChatML chat template used by all Qwen family architectures.
//   <|im_start|>role\n…<|im_end|>\n
// Thinking defaults ON.  When disabled (explicitly or via a "/no_think"
// soft-switch in any message), the empty "<think>\n\n</think>\n\n" block is
// injected after the assistant header and the soft-switch tokens are stripped
// from the rendered content.
class QwenChatTemplate : public ChatTemplate {
public:
    std::string render(const std::vector<ChatMessage>& history,
                       bool add_assistant_prompt,
                       std::optional<bool> enable_thinking = std::nullopt) const override;
    std::string turn_end_suffix() const override;
};

// Gemma chat template:  <start_of_turn>role\n…<end_of_turn>\n
// "system" has no first-class slot — content is emitted as a "user" turn
// matching the HF reference template behaviour.  Gemma 3 has no
// reasoning channel, so enable_thinking is ignored.
class GemmaChatTemplate : public ChatTemplate {
public:
    std::string render(const std::vector<ChatMessage>& history,
                       bool add_assistant_prompt,
                       std::optional<bool> enable_thinking = std::nullopt) const override;
    std::string turn_end_suffix() const override;
};

// Gemma 4 (IT) native chat template:  <|turn>role\n…<turn|>\n
//
// Distinct from Gemma 3's <start_of_turn>/<end_of_turn> markers — the
// 26B-A4B-It model was trained on this format (per the GGUF
// tokenizer.chat_template), and rendering with the pre-G4 markers makes
// the model hallucinate tool-call tokens because the prompt structure it
// sees doesn't match its training distribution.
//
// "assistant" role maps to "model" (HF convention).  "system" is rendered
// as its own turn (no role mapping to "user" like Gemma 3 — Gemma 4's
// native template gives system content a first-class system turn).
//
// When add_assistant_prompt is true, the template emits the empty
// thinking-channel marker (<|channel>thought\n<channel|>) so the IT model
// goes straight to user-facing output instead of emitting thinking tokens.
// This is the enable_thinking=false rendering; thinking defaults OFF for G4
// (nullopt → false), preserving that behaviour.  enable_thinking=true omits
// the marker, letting the model emit its thinking channel.
// Tool-calling rendering and the full thinking-channel are out of scope
// for G4 (per docs/plan-gemma-impl.md → Phase G4 → "Out of scope").
//
// turn_end_suffix returns "<turn|>\n" — but EOS = 106 in the GGUF resolves
// to <turn|>, so generation typically stops on the EOS token before the
// suffix is consulted by the CLI.
class Gemma4ChatTemplate : public ChatTemplate {
public:
    std::string render(const std::vector<ChatMessage>& history,
                       bool add_assistant_prompt,
                       std::optional<bool> enable_thinking = std::nullopt) const override;
    std::string turn_end_suffix() const override;
};

// Qwen4 (qwen4exp) — its GGUF template (sha 50383841da44f207), without tools;
// the tool path renders the same turns in loader/tool_format (Qwen4ToolFormat),
// and test_tool_format.cpp checks the two agree on every tool-free case.
//   <|im_start|>system\nReasoning effort is set to E.<|im_end|>\n   (always)
//   <|im_start|>system|user\nC<|im_end|>\n                          (developer → system)
//   <|im_start|>assistant\n<think>R</think>C<|im_end|>\n            (R, C trimmed)
//   generation: <|im_start|>assistant\n<think>   (+ "</think>" when thinking is off)
// E is "high", or "off" when enable_thinking is false. No "/no_think" soft
// switch: Qwen4's template has none.
class Qwen4ChatTemplate : public ChatTemplate {
public:
    std::string render(const std::vector<ChatMessage>& history,
                       bool add_assistant_prompt,
                       std::optional<bool> enable_thinking = std::nullopt) const override;
    std::string turn_end_suffix() const override;
    bool opens_reasoning(std::optional<bool> enable_thinking) const override {
        return enable_thinking != false;
    }
};

// Muse Glimmer: rendered by its tool format (loader/tool_format, Atem), the one
// place that knows the turn structure. No tools are declared and the date line is
// left out: the server passes the date itself. A history of only a system message
// renders the system turn alone.
class MuseChatTemplate : public ChatTemplate {
public:
    std::string render(const std::vector<ChatMessage>& history,
                       bool add_assistant_prompt,
                       std::optional<bool> enable_thinking = std::nullopt) const override;
    std::string turn_end_suffix() const override;
    bool appends_turns() const override { return false; }
};
