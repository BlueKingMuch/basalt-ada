"""The Qwen4 dialect: prompts from the model's own chat encoder (serve/models/qwen4_encoding.py), which has no Jinja template,
and a reply of compact thinking (`<think>` reasoning `</think>` answer, nothing between), then `<tool_call>` calls.

The pack says it is Qwen4's by `CHAT_PROTOCOL_KEY` (serve/models) holding `QWEN4_PROTOCOL` in its metadata; a pack that carries the model's compatibility Jinja
template is told by what that template writes (`is_qwen4_template`).
"""
from __future__ import annotations

from serve import frontend
from serve.models.qwen import Qwen
from serve.models.qwen4_encoding import Qwen4ChatEncoder

QWEN4_PROTOCOL = "qwen4"        # the value of the pack's CHAT_PROTOCOL_KEY


class Qwen4Template:
    """Renders messages with Qwen4's encoder, taking the keyword arguments of its Jinja template: `enable_thinking`,
    `reasoning_effort` (xhigh, high, low, off) and `preserve_thinking`. A request the encoder refuses is a 400."""

    source = "qwen4 encoder (serve/models/qwen4_encoding.py)"

    def __init__(self):
        self.encoder = Qwen4ChatEncoder()

    def render(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None, reasoning_effort=None,
               preserve_thinking=True, **_):
        try:
            return self.encoder.render_string(messages, tools, add_generation_prompt=add_generation_prompt,
                                              enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
                                              preserve_thinking=preserve_thinking)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            raise frontend.TemplateRequestError(str(e)) from None


class Qwen4Parser(frontend.OutputParser):
    """The reply as the model's reference parser reads it: reasoning ends at `</think>` only, the answer and the text
    before a call are taken as written, and a call opens at `<tool_call>` (a bare `<function=` is text).

    When bound to a Qwen4 tokenizer whose `</think>`, `<tool_call>` and `</tool_call>` entries are type-3 control
    tokens, token IDs distinguish structural delimiters from plain BPE mentions: plain-BPE `</think>` or `<tool_call>`
    in thoughts, prose, code fences or tool arguments stays literal text, while the real control tokens unconditionally
    close reasoning and open/close tool calls regardless of surrounding Markdown fences or quotes."""
    trim_newlines = False
    call_in_reasoning = False
    keep_reasoning_fence = False

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False, tok=None):
        super().__init__(thinking=thinking, tools=tools, stream_tools=stream_tools)
        self._ctrl_mode = False
        self._ctrl_open = False
        self._think_end_id: int | None = None
        self._call_start_id: int | None = None
        self._call_end_id: int | None = None
        if tok is not None:
            self.bind_tokenizer(tok)

    def bind_tokenizer(self, tok) -> None:
        special = getattr(tok, "special_tokens", None) or {}
        types = getattr(tok, "token_types", None) or ()

        def ctrl_id(lit: str) -> int | None:
            tid = special.get(lit)
            return tid if tid is not None and 0 <= tid < len(types) and types[tid] == 3 else None

        te = ctrl_id(frontend.THINK_END)
        cs = ctrl_id(frontend.CALL_START)
        ce = ctrl_id(frontend.CALL_END)
        if te is not None and cs is not None and ce is not None:
            self._ctrl_mode = True
            self._single_call_buf = True
            self._ctrl_call_buf = True
            self._think_end_id, self._call_start_id, self._call_end_id = te, cs, ce

    def feed_opening(self, opening_text: str) -> list[frontend.Event]:
        if self._ctrl_mode and opening_text.startswith(frontend.CALL_START):
            return (self.feed_token(self._call_start_id, frontend.CALL_START)
                    + self._feed_plain(opening_text[len(frontend.CALL_START):]))
        return self.feed(opening_text)

    def _emit_call_body(self, body: str, closed: bool) -> list[frontend.Event]:
        out: list[frontend.Event] = []
        if self.stream_tools:
            self._buf = body + (frontend.CALL_END if closed else "")
            self._scan_tail = None
            self._param_has_end = True
            self._param_wait_tags = False
            out += self._scan(final=True)
            if closed or self.ss == "done":
                out += self._close_scan()
        self._buf = ""
        s = body.strip()
        if not s.startswith(frontend.FUNC_START) or ">" not in s or (not closed and frontend.FUNC_END not in body):
            out.append(frontend.Event("content", self._track(
                frontend.CALL_START + body + (frontend.CALL_END if closed else ""))))
            self._reset_scan()
            self.state, self.lead = "content", True
            return out
        name = s[len(frontend.FUNC_START):].split(">", 1)[0]
        try:
            call = frontend.parse_tool_call(body, self.schemas.get(name))
        except ValueError:
            out.append(frontend.Event("content", self._track(
                frontend.CALL_START + body + (frontend.CALL_END if closed else ""))))
            self._reset_scan()
            self.state, self.lead = "content", True
            return out
        if self.scall is not None:
            call.id = self.scall.id
        out.append(frontend.Event("tool_call", call=call))
        self._reset_scan()
        self.state, self.lead = "content", True
        return out

    def _feed_plain(self, piece: str) -> list[frontend.Event]:
        if not piece:
            return []
        if self.state == "call":
            self._call_parts.append(piece)
            if self.stream_tools:
                if self._param_wait_tags:
                    pchunk = self._param_tail + piece
                    got_param_end = frontend.PARAM_END in pchunk
                    self._param_tail = pchunk[-(len(frontend.PARAM_END) - 1):]
                    if got_param_end:
                        self._param_wait_tags = False
                elif self.ss == "raw":
                    if not self._param_has_end:
                        pchunk = self._param_tail + piece
                        if frontend.PARAM_END in pchunk:
                            self._param_has_end = True
                        self._param_tail = pchunk[-(len(frontend.PARAM_END) - 1):]
                elif self._scan_tail is not None:
                    self._scan_tail += piece
                return self._scan(final=False)
            return []
        if self._ctrl_open:
            self.buf += piece
            rest = self.buf[len(frontend.CALL_START):].lstrip()
            if len(rest) < len(frontend.FUNC_START) and frontend.FUNC_START.startswith(rest):
                return []
            self._ctrl_open = False
            if not rest.startswith(frontend.FUNC_START):
                text, self.buf = self.buf, ""
                return ([self._reasoning(text)] if self.state == "reasoning"
                        else [frontend.Event("content", self._track(text))])
            if self.state == "reasoning":
                self._reset_track(keep_fence=False)
            body = self.buf[len(frontend.CALL_START):]
            self.state, self.lead = "call", False
            self._reset_scan()
            self._buf = body
            self._scan_tail = body
            return self._scan(final=False) if self.stream_tools else []
        if self.state == "reasoning":
            return [self._reasoning(piece)]
        if self.lead:
            s = (self.buf + piece).lstrip("\n")
            self.buf = ""
            if not s:
                return []
            piece, self.lead = s, False
        return [frontend.Event("content", self._track(piece))]

    def feed_token(self, tid: int, piece: str) -> list[frontend.Event]:
        if not self._ctrl_mode:
            return self.feed(piece)
        if tid == self._think_end_id:
            prefix = piece[:-len(frontend.THINK_END)] if piece.endswith(frontend.THINK_END) else ""
            out = self._feed_plain(prefix) if prefix else []
            if self.state == "reasoning":
                if self.buf:
                    out.append(self._reasoning(self.buf))
                    self.buf = ""
                self._ctrl_open = False
                if self.line:
                    self._track("\n")
                self.state, self.lead = "content", self.trim_newlines
                self._reset_track(keep_fence=self.keep_reasoning_fence)
                return out
            return out + self._feed_plain(frontend.THINK_END)
        if tid == self._call_start_id:
            prefix = piece[:-len(frontend.CALL_START)] if piece.endswith(frontend.CALL_START) else ""
            out = self._feed_plain(prefix) if prefix else []
            if self.state == "call":
                out += self._emit_call_body(self.buf, closed=False)
            elif self._ctrl_open:
                text, self.buf, self._ctrl_open = self.buf, "", False
                out.append(self._reasoning(text) if self.state == "reasoning"
                           else frontend.Event("content", self._track(text)))
            elif self.state == "reasoning":
                if self.buf:
                    out.append(self._reasoning(self.buf))
                    self.buf = ""
            else:
                if self.lead:
                    self.buf = self.buf.lstrip("\n")
                    self.lead = False
                if self.buf and (self.buf.strip() or not self.trim_newlines):
                    text = self.buf.rstrip("\n") if self.trim_newlines else self.buf
                    out.append(frontend.Event("content", self._track(text)))
                self.buf = ""
            self._ctrl_open = True
            self.buf = frontend.CALL_START
            self.lead = False
            return out
        if tid == self._call_end_id:
            prefix = piece[:-len(frontend.CALL_END)] if piece.endswith(frontend.CALL_END) else ""
            out = self._feed_plain(prefix) if prefix else []
            if self.state == "call":
                return out + self._emit_call_body(self.buf, closed=True)
            if self._ctrl_open:
                text = self.buf + frontend.CALL_END
                self.buf, self._ctrl_open = "", False
                out.append(self._reasoning(text) if self.state == "reasoning"
                           else frontend.Event("content", self._track(text)))
                return out
            return out + self._feed_plain(frontend.CALL_END)
        return self._feed_plain(piece)

    def feed(self, delta: str, *, final: bool = False) -> list[frontend.Event]:
        if self._ctrl_mode:
            return self._feed_plain(delta)
        return super().feed(delta, final=final)

    def finish(self) -> list[frontend.Event]:
        if not self._ctrl_mode:
            return super().finish()
        if self._ctrl_open:
            text, self.buf, self._ctrl_open = self.buf, "", False
            return ([self._reasoning(text)] if self.state == "reasoning"
                    else [frontend.Event("content", self._track(text))])
        if self.state == "call":
            body = self.buf
            if body.rstrip().endswith(frontend.CALL_END):
                cut_at = body.rfind(frontend.CALL_END)
                return self._emit_call_body(body[:cut_at], closed=True)
            out = self._scan(final=True) if self.stream_tools else []
            if self.stream_tools and self.scall is not None:
                if self.ss == "done":
                    try:
                        call = frontend.parse_tool_call(self.buf, self.schemas.get(self.scall.name))
                        call.id = self.scall.id
                    except ValueError:
                        call = self.scall
                    out.append(frontend.Event("tool_call", call=call))
                self.buf = ""
                self._reset_scan()
                return out
            text = frontend.CALL_START + self.buf
            self.buf = ""
            self._reset_scan()
            out.append(frontend.Event("content", self._track(text)))
            return out
        if self.buf:
            kind = "reasoning" if self.state == "reasoning" else "content"
            text, self.buf = self.buf, ""
            return [self._reasoning(text) if kind == "reasoning" else frontend.Event("content", self._track(text))]
        return []


class Qwen4(Qwen):
    """Qwen4 (`Qwen4-35B-A3B`): the same tool calls as Qwen3.5, thinking written compactly, the effort in the system
    turn (xhigh, high, low or off) and the tool results in their own role."""
    name = "qwen4"
    reasoning_close = "</think>"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.</think>"
    effort_turn = ""
    strict_literals = True      # the encoder reads all message text as data: it never becomes a control token

    def template(self, source):
        return Qwen4Template()

    def video_text(self, times, rows):
        # Qwen4's processor replaces only the marker's pad, so the template's own start and end stay around the groups
        return "<|vision_start|>" + super().video_text(times, rows) + "<|vision_end|>"

    def parser(self, thinking, tools, stream_tools=True, tok=None):
        return Qwen4Parser(thinking=thinking, tools=tools, stream_tools=stream_tools, tok=tok)

    def effort_level(self, level):
        """The frontend's level as the encoder takes it: it knows xhigh, high and low, so medium is high, its default."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return {"max": "xhigh", "xhigh": "xhigh", "high": "high", "medium": "high", "low": "low"}.get(level, level)


def is_qwen4_template(source: str) -> bool:
    """A template that writes thinking off as `<think></think>` (Qwen3.5's writes it with newlines): Qwen4's."""
    try:
        prompt = frontend.ChatTemplate(source).render([{"role": "user", "content": "x"}], enable_thinking=False)
    except Exception:       # a template that cannot render this is not Qwen4's
        return False
    return prompt.endswith("<think></think>")
