"""GUI integration. Chat, archive review and confirmed filesystem tasks stay separate."""

import json
import queue
import re
import subprocess
import threading
from pathlib import Path
from tkinter import filedialog, messagebox

from motion import Motion
from workspace import Workspace, intent


class Conversation:
    def __init__(self):
        self.proc = None
        self.queue = queue.Queue()
        self.closed = False

    def request(self, q, status, extra=None):
        try:
            if self.proc is None or self.proc.poll() is not None:
                config = Path.home() / ".cache" / "xavier-desk" / "python.txt"
                if not config.is_file():
                    raise OSError("Local chat needs the separate model setup.")
                self.proc = subprocess.Popen(
                    [
                        config.read_text().strip(),
                        "-B",
                        str(Path(__file__).with_name("conversation.py")),
                    ],
                    creationflags=subprocess.CREATE_NO_WINDOW,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
            if self.closed:
                self.close()
                return
            msg = dict(
                question=q,
                status=status,
                clear=q.lower() in ("clear chat", "forget this conversation"),
            )
            if extra:
                msg.update(extra)
            self.proc.stdin.write((json.dumps(msg) + "\n").encode("ascii"))
            self.proc.stdin.flush()
            data = json.loads(self.proc.stdout.readline())
            if "error" in data:
                raise RuntimeError(data["error"])
            self.queue.put(data)
        except Exception as e:
            self.queue.put(dict(error=str(e)[:240]))

    def close(self):
        self.closed = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()


class Tools:
    def __init__(self, app):
        self.app = app
        self.files = Workspace(app.world.folder / "Tasks")
        self.chat = Conversation()
        self.motion = None
        self.preview = None
        self.generation = 0
        self.busy = False

    def discover(self):
        from discover_ui import show

        return show(self)

    def discover_request(self, text, info):
        if self.busy:
            return self.app.reply("Please wait until I finish.")
        self.reset()
        self.app.world.lab = None
        self.app.write("You", text)
        self.ask_chat(text, info)

    def browse(self):
        folder = filedialog.askdirectory(
            title="Choose a local folder to inspect", mustexist=True
        )
        if folder:
            try:
                self.reset()
                self.app.world.lab = None
                self.app.reply(self.files.choose(folder))
            except Exception as e:
                self.app.reply(str(e))

    def reset(self):
        self.generation += 1
        self.preview = None
        self.motion = None
        self.files.pending = None

    def review(self):
        if self.busy:
            return self.app.reply("Please wait for the current operation.")
        if self.preview:
            plan, self.preview = self.preview, None
            if not messagebox.askyesno(
                "Approve this plan?",
                plan["description"] + "\n\nRun the steps and verify these outputs?",
                parent=self.app.root,
                default="no",
            ):
                return self.app.reply("Cancelled. No plan outputs created.")
            self.ask_chat("", dict(mode="execute", token=plan["token"]))
            return
        plan = self.files.pending
        if plan is None:
            return self.app.reply(
                "Ask for an inventory, duplicate check or organized copies first."
            )
        details = f"Source  {plan['root']}\nFiles  {len(plan['files'])} at the top level\nAction  {plan['action']}\nDestination  {self.files.output}\n\nCreate a new output folder? Your originals will stay in place."
        if not messagebox.askyesno(
            "Review file operation", details, parent=self.app.root, default="no"
        ):
            self.files.pending = None
            return self.app.reply("Cancelled. No files written.")
        try:
            out = self.files.execute(plan)
            self.app.reply("I verified the new output in " + str(out))
        except Exception as e:
            self.app.reply(
                "I could not confirm the operation. A partial output folder may exist. "
                + str(e)[:160]
            )

    def notes(self):
        directory = self.app.world.folder / "Notes"
        return {
            p.stem: p.read_text(encoding="utf8")
            for p in sorted(directory.glob("[0-9][0-9].txt"))
            if not p.is_symlink() and p.stat().st_size <= 600
        }

    def memory(self, q):
        directory = self.app.world.folder / "Notes"
        notes = self.notes()
        if q.lower().startswith("remember that "):
            note = q[len("remember that ") :].strip()
            if not 1 <= len(note) <= 140:
                return "Please give me a note of 1 to 140 characters."
            if note in notes.values():
                return "I have that note already."
            if len(notes) >= 8:
                return "The eight note slots are full. Earlier notes are unchanged."
            if not messagebox.askyesno(
                "Save a local note?",
                f"{note}\n\nSave as plain text and include in future local chats? Avoid secrets.",
                default="no",
                parent=self.app.root,
            ):
                return "Nothing saved."
            directory.mkdir(parents=True, exist_ok=True)
            slot = next(f"{i:02}" for i in range(1, 9) if f"{i:02}" not in notes)
            with (directory / (slot + ".txt")).open("x", encoding="utf8") as f:
                f.write(note)
            return (
                "Saved local note " + slot + ". Ask What do you remember? to review it."
            )
        match = re.fullmatch(r"forget note 0?([1-8])", q.lower())
        if match:
            slot = "0" + match[1]
            if slot not in notes:
                return "That slot is empty."
            if not messagebox.askyesno(
                "Forget this note?", notes[slot], default="no", parent=self.app.root
            ):
                return "Note unchanged."
            (directory / (slot + ".txt")).unlink()
            return "Note removed. Use Clear chat to remove recent conversation context."
        return (
            "\n".join(f"{i}  {v}" for i, v in notes.items())
            or "No personal notes saved."
        )

    def ask_chat(self, q, extra=None):
        if self.busy:
            self.app.reply(
                "I am still answering your previous message. Please send that again when I finish."
            )
            return
        status = "No action was taken for this message."
        if self.motion:
            status += " Motion simulation. " + self.motion.status()
        if self.files.pending:
            status += " A file preview awaits review."
        notes = self.notes()
        if notes:
            status += " User-approved notes: " + json.dumps(
                list(notes.values()), ensure_ascii=False
            )
        self.busy = True
        self.started = self.generation
        self.app.write(
            "Xavier",
            "Working on the approved plan..."
            if extra and extra["mode"] == "execute"
            else "Thinking locally...",
        )
        threading.Thread(
            target=self.chat.request, args=(q, status, extra), daemon=True
        ).start()
        self.app.root.after(120, self.poll)

    def poll(self):
        try:
            text = self.chat.queue.get_nowait()
        except queue.Empty:
            self.app.root.after(120, self.poll)
            return
        self.busy = False
        if "error" in text:
            return self.app.reply("I stopped. " + text["error"])
        if "preview" in text:
            if self.started != self.generation:
                return self.app.reply("Discarded an obsolete preview.")
            self.preview = text["preview"]
            if self.preview.get("discovery"):
                self.app.write(
                    "Xavier", self.preview["description"] + "\nClick Review to approve."
                )
                return
            return self.app.reply(
                self.preview["description"]
                + "\nClick Review if these outputs match your request."
            )
        if "completed" in text:
            done = text["completed"]
            return self.app.reply(
                f"Verified {len(done['goals'])} outputs in {len(done['actions'])} attempts.\n"
                + done["folder"]
                + ("\nSkill memory: " + done["memory"] if "memory" in done else "")
            )
        self.app.reply("Chat only - " + text["text"])

    def route(self, q):
        text = q.lower().strip().rstrip(".!?")
        if text.startswith("plan ") or text == "plan task":
            if self.busy:
                return "Please wait for the current operation."
            self.reset()
            self.app.world.lab = None
            self.ask_chat(
                q.strip()[5:],
                dict(
                    mode="preview",
                    root=str(self.files.root) if self.files.root else None,
                ),
            )
            return ""
        if self.preview and text in ("status", "why", "plan"):
            return self.preview["description"]
        if text in (
            "stop",
            "cancel",
            "no",
            "never mind",
            "don't save",
            "do not save",
        ) and (self.preview or self.busy):
            self.generation += 1
            self.preview = None
            return "Unapproved previews cancelled. An already approved job may still finish."
        if self.preview and not text.startswith("chat "):
            self.preview = None
            if text in ("continue", "yes", "run", "do it"):
                return "Use Review for plan approval. Request a fresh plan."
        if text in {"what do you remember", "show notes"} or text.startswith(
            ("remember that ", "forget note ")
        ):
            return self.memory(q.strip())
        if text.startswith("chat ") or text in (
            "clear chat",
            "forget this conversation",
        ):
            self.ask_chat(q[5:] if text.startswith("chat ") else q)
            return ""
        if (
            text in ("cancel", "stop", "no", "never mind", "don't save", "do not save")
            and self.files.pending
        ):
            self.files.pending = None
            return "File preview cancelled. Nothing written."
        if text in ("motion lab", "open motion lab", "start motion lab"):
            self.reset()
            self.app.world.lab = None
            self.motion = Motion(self.app.world.folder)
            return self.motion.intro()
        if text in ("exit motion", "exit motion lab", "exit lab") and self.motion:
            self.motion = None
            return "Back to research. " + self.app.world.status()
        if text in ("switch lab", "open switch lab", "start lab", "new machine"):
            self.reset()
            return None
        if (
            self.files.root
            and not self.motion
            and self.app.world.lab is None
            and re.search(r"\b(and|then|plus)\b", text)
            and re.search(
                r"\b(files?|folder|copies|archive|zip|inventory|duplicates?|csv|compress|summary)\b",
                text,
            )
        ):
            return self.route("plan " + q)
        kind = intent(text)
        if kind:
            self.motion = None
            self.app.world.lab = None
            return self.files.plan(kind)
        if self.files.pending:
            self.files.pending = None
            if text in ("yes", "save", "continue", "confirm", "run", "do it"):
                return "For file changes use the Review button. Please request the preview again."
        if self.motion:
            result = self.motion.ask(text)
            if result is None:
                self.ask_chat(q)
                return ""
            return result
        return None
