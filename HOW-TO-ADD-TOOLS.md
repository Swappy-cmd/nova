# Adding or editing Nova's tools

Everything Nova can *do* is one Python function in
`~/AI/companion/companion/tools.py`. Adding a tool = adding one function with a
decorator. No other file needs to change. Restart with `ai stop && ai start`.

Below is a prompt you can paste into ChatGPT / Claude / Gemini so it can guide
you. It is self-contained; the model does not need to see the code.

---

## PROMPT — copy everything between the lines

```
I have a local voice assistant ("Nova") written in Python 3.12. It runs on my
Fedora laptop, talks to an Ollama model (qwen3.5:9b) that supports tool
calling, listens with faster-whisper and speaks with Kokoro. I want you to
help me ADD or EDIT one of its tools. Please ask me what the tool should do,
then write the complete code for it following the contract below exactly,
and tell me how to test it.

### Where tools live
File: ~/AI/companion/companion/tools.py
Every tool is a function decorated with @tool(...). The decorator registers
a JSON schema (what the model sees) and the handler (what runs). Nothing
else needs editing. After saving I restart with:  ai stop && ai start
Log file to check while testing:  ai logs   (or ~/.local/share/companion/daemon.log)
I can test a tool without speaking:  ai ask "some request"

### The contract
```python
@tool(name, description, params=None, required=None, needs=None)
def _handler(ctx, **kwargs) -> str:
```
- name: snake_case string, unique.
- description: one or two sentences the MODEL reads to decide when to call it.
  Be explicit about WHEN to use it and when NOT to. This matters a lot with a
  9B model: vague descriptions mean the tool never gets called.
- params: JSON-schema "properties" dict, e.g.
  {"path": {"type": "string", "description": "file path"},
   "count": {"type": "integer"},
   "mode": {"type": "string", "enum": ["a", "b"]}}
- required: list of param names that must be present.
- needs: optional name of a config flag; the tool is only offered to the
  model when that flag is true in ~/.config/companion/config.json
  (existing flags: allow_control, allow_shell, web_search).
- The handler receives ctx (see below) plus the params as keyword args.
  Give defaults for any optional param.
- It MUST return a short string. That string is fed back to the model, which
  turns it into speech. Keep it under ~500 characters unless it is content
  the user asked for (a file, search results). Never return None.
- It must never raise for expected failures: return a sentence like
  "no such file: ..." instead. Unexpected exceptions are caught and reported
  as "<name> failed: ..." but that is a worse experience.
- It must not block for long: anything over ~10 s should start a background
  thread and return "started; I'll announce when done", then call
  ctx._announce("...") from the thread when finished (see videos.py pattern).

### What `ctx` gives you (the running daemon)
ctx.cfg            config object: .model, .voice, .name, .user_name, ...
ctx.memory         long-term memory (SQLite):
                     .remember(text, kind="fact") -> (id, is_new)
                     .recall(query, k=8) -> [ {id, text, kind, score}, ... ]
                     .forget(id) -> bool
                     .add_reminder(due_unix_ts, text) -> id
                     .pending_reminders() -> [ {id, due, text}, ... ]
ctx.cstate         current state (current-state.md): .add(section, text), .remove(section, text),
                   .replace(section, [items]), .as_prompt()
ctx.speaker        the voice:
                     .say(text)   speak now (queues sentence by sentence)
                     .stop()      cut playback
ctx.llm            Ollama client: .complete(prompt, system="", max_tokens=400) -> str
                   (one-shot, no tools; use for summarising, classifying, etc.)
ctx.look_at_screen(question) -> str   screenshot + vision model answer
ctx.click_at(x, y, button, count) -> str
ctx.devices        keyboard/mouse: .type_text(s), .press("ctrl+t"), .scroll(n),
                   .move_to(fx, fy) with fractions 0..1, .click("left")
ctx.guard.check()  MUST be called before every keyboard/mouse action: it
                   pauses while the human is using the machine and raises
                   ControlError if the user said "stop".
ctx.confirm(question) -> bool   speaks the question, waits for the user to
                   say yes/no (45 s timeout). Use before anything risky.
ctx.set_muted(bool)
ctx.videos.start(notes, title, model, voice) -> str   background study video
ctx._announce(text)   speak + notify + add to context (from background threads)

### Helpers already in tools.py you may reuse
_safe_path(p) -> Path      resolves ~ and relative-to-home, refuses paths
                           outside the home folder (raises ValueError)
_resolve_or_find(p)        exact path, or case-insensitive search of the home
                           folder by name (raises FileNotFoundError with a
                           helpful message)
_find(name, folder, limit) recursive case-insensitive name search
parse_when("tomorrow 8am" | "in 20 minutes" | ISO) -> datetime
_strip_html(s)             HTML -> readable text
NOTES_DIR                  ~/Documents/companion-notes

### Rules I want kept (safety)
- Only read/write inside the home folder (use _safe_path).
- Anything destructive or irreversible must go through ctx.confirm().
- Never call sudo, never run shell commands built from model text without
  ctx.confirm(); there is already a confirmed `run_command` tool.
- No network calls except plain HTTPS GET/POST with httpx and a 20-30 s timeout.
- Keep returned text short and spoken-friendly (no markdown, no tables).

### A complete example (already in the file) — copy its shape
```python
@tool("save_note", "Write a markdown note to the user's notes folder (study notes, summaries, lists).",
      {"title": {"type": "string"}, "content": {"type": "string", "description": "markdown"}},
      ["title", "content"])
def _save_note(ctx, title: str, content: str):
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60] or "note"
    p = NOTES_DIR / f"{dt.datetime.now():%Y-%m-%d}-{slug}.md"
    p.write_text(f"# {title}\n\n{content.strip()}\n")
    return f"saved to {p}"
```

### Making sure the model actually calls it
The daemon nudges the model once if a request obviously needed a tool that
was not called. That mapping is in ~/AI/companion/companion/daemon.py, the
list `_INTENT_TOOLS`: pairs of (regex over what the user said, {tool names}).
If my new tool is one the model tends to "talk about instead of calling",
add a line there, e.g.
    (re.compile(r"\b(play|put on)\b.{0,30}\bmusic\b", re.I), {"play_music"}),
Also add one sentence to the system prompt in daemon.py, method
`_system_prompt`, telling the model when to use it.

### Existing tools (do not duplicate; edit instead)
remember, recall, forget, update_state, set_reminder, list_reminders,
cancel_reminder, current_datetime, save_note, read_clipboard, look_at_screen,
click_at, type_text, press_keys, scroll, open_app, run_command (confirmed),
web_search, fetch_page, read_file, read_aloud, find_files, list_files,
make_study_video, mute_microphone, stop_automation.

### How I test
1. Save the file.  2. ai stop && ai start   3. ai ask "<a request that should trigger it>"
4. Check `ai logs` for a line like:  tool <name>({...}) -> <result>
If the log shows no tool call, improve the description or add an _INTENT_TOOLS line.
If it shows "<name> failed: ...", that is the Python exception to fix.

Now ask me what the tool should do.
```

---

## Tips from building the first 25

- **The description is the API.** "Search the web" got called for weather,
  "Fetch a page" almost never — until the description said when.
- Small models narrate ("I'll set that reminder…") instead of acting. The
  `_INTENT_TOOLS` nudge exists for that; use it for any tool tied to a clear
  phrase.
- Return *what happened*, not the raw data, unless the data is the point.
- Long-running work → background thread + `ctx._announce`. `videos.py` is the
  template.
- Anything touching keyboard/mouse: `ctx.guard.check()` before **each** action,
  not once at the top.
