"""Xavier Desk local desktop pilot. Run with Python 3.11+ on Windows."""

import os
import subprocess
import tkinter as tk
from pathlib import Path
from tkinter import filedialog
from tkinter.scrolledtext import ScrolledText

from desktop_tools import Tools
from world import Desk

BASE = Path(__file__).resolve().parent
VOICE = """$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$s=New-Object System.Speech.Synthesis.SpeechSynthesizer
try {$s.Speak([Console]::In.ReadToEnd())} finally {$s.Dispose()}"""
LISTEN = """$ErrorActionPreference='Stop'
Add-Type -AssemblyName System.Speech
$r=New-Object System.Speech.Recognition.SpeechRecognitionEngine
try {
$r.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))
$r.SetInputToDefaultAudioDevice()
$x=$r.Recognize([TimeSpan]::FromSeconds(6))
if($x){[Console]::OutputEncoding=[Text.Encoding]::UTF8;[Console]::Write($x.Text)}
}finally{$r.Dispose()}"""


def speech(command, text=None):
    exe = (
        Path(os.environ["SystemRoot"])
        / "System32/WindowsPowerShell/v1.0/powershell.exe"
    )
    p = subprocess.Popen(
        [str(exe), "-NoProfile", "-NonInteractive", "-Command", command],
        creationflags=subprocess.CREATE_NO_WINDOW,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if text:
        p.stdin.write(text.encode("ascii", errors="replace"))
    p.stdin.close()
    return p


class App:
    def __init__(self, root):
        self.root = root
        root.title("Xavier Desk   /   Research pilot")
        root.geometry("880x660")
        root.minsize(805, 560)
        root.configure(bg="#102532")
        self.world = Desk(BASE / "Reports")
        self.tools = Tools(self)
        self.voice = None
        self.mic = None
        root.protocol("WM_DELETE_WINDOW", self.close)

        def bar():
            f = tk.Frame(root, bg="#102532")
            f.pack(fill="x", padx=24, pady=7)
            return f

        def btn(parent, text, fn, main=False):
            b = tk.Button(
                parent,
                text=text,
                command=fn,
                font=("Segoe UI", 10, "bold"),
                bd=0,
                bg="#65DFC7" if main else "#234457",
                fg="#112631" if main else "#F0F6FF",
                padx=13,
                pady=8,
                cursor="hand2",
            )
            b.pack(side="left", padx=(0, 6))
            return b

        h = bar()
        tk.Label(
            h,
            text="Xavier Desk",
            bg="#102532",
            fg="#F3F8FF",
            font=("Segoe UI", 23, "bold"),
        ).pack(side="left")
        tk.Label(
            h,
            text="RESEARCH PILOT    /    LOCAL    /    READ-ONLY INPUTS",
            bg="#102532",
            fg="#76DDC9",
            font=("Segoe UI", 9, "bold"),
        ).pack(side="right")
        top = bar()
        btn(top, "Select ZIPs", self.browse, True)
        btn(top, "Sample study", self.sample)
        btn(top, "Switch Lab", lambda: self.submit("Switch lab"))
        btn(top, "Open reports", lambda: os.startfile(self.world.folder))
        self.speak = tk.BooleanVar(value=False)
        tk.Checkbutton(
            top,
            text="Speak replies",
            variable=self.speak,
            command=self.stop_voice,
            selectcolor="#234457",
            bg="#102532",
            fg="#E1EEF8",
            activebackground="#102532",
            activeforeground="white",
            font=("Segoe UI", 10),
        ).pack(side="right")
        actions = bar()
        btn(actions, "Motion Lab", lambda: self.submit("Motion Lab"), True)
        btn(actions, "Folder", self.tools.browse)
        btn(actions, "Discover", self.tools.discover, True)
        btn(actions, "Plan", self.plan, True)
        btn(actions, "Review", self.tools.review)
        tk.Label(
            actions,
            text="Preview first",
            font=("Segoe UI", 10),
            fg="#B5D0DB",
            bg="#102532",
        ).pack(side="right")
        self.log = ScrolledText(
            root,
            height=9,
            wrap=tk.WORD,
            font=("Segoe UI", 11),
            bg="#F6F9FC",
            fg="#102532",
            bd=0,
            padx=20,
            pady=14,
            spacing3=4,
        )
        self.log.pack(fill="both", expand=True, padx=24, pady=10)
        self.log.tag_configure(
            "Xavier", font=("Segoe UI", 10, "bold"), foreground="#027A68"
        )
        self.log.tag_configure(
            "You", font=("Segoe UI", 10, "bold"), foreground="#385CAB"
        )
        row = bar()
        for item in ("Step", "Why", "Status", "Pause", "Continue"):
            btn(row, item, lambda q=item: self.submit(q), item == "Continue")
        tk.Label(
            row,
            text="Continue finishes the task",
            font=("Segoe UI", 10),
            fg="#B5D0DB",
            bg="#102532",
        ).pack(side="right")
        row = bar()
        self.entry = tk.Entry(row, font=("Segoe UI", 12), bd=0, fg="#112631")
        self.entry.pack(side="left", fill="x", expand=True, ipady=9, padx=(0, 10))
        self.entry.bind("<Return>", lambda e: self.send())
        self.listen = btn(row, "Dictate", self.dictate)
        btn(row, "Send", self.send, True)
        tk.Label(
            root,
            text="Dictate uses the Windows microphone on request. Review text before sending.",
            bg="#102532",
            fg="#B5D0DB",
            font=("Segoe UI", 9),
        ).pack(pady=(0, 11))
        self.reply(
            "Choose Discover to learn a CSV change from examples or a description. For folder tasks choose Folder, type 'find duplicates and make a ZIP', then click Plan. Review approves the whole task. Use Send for chat. Choose Motion Lab to teach me how a robot moves. Sample study opens the X16 research task. Type Chat before a message for conversation only."
        )
        self.entry.focus_set()

    def write(self, who, msg):
        self.log.config(state="normal")
        self.log.insert("end", who + "\n", who)
        self.log.insert("end", msg + "\n\n")
        self.log.config(state="disabled")
        self.log.see("end")

    def stop_voice(self):
        if self.voice and self.voice.poll() is None:
            self.voice.terminate()

    def reply(self, msg):
        self.write("Xavier", msg)
        if self.speak.get() and self.mic is None:
            self.stop_voice()
            try:
                self.voice = speech(VOICE, msg[:520])
            except OSError:
                self.write("Xavier", "Speech is unavailable. You can continue in text.")

    def sample(self):
        self.tools.reset()
        path = BASE / "Sample" / "X16_RULE_EVIDENCE.zip"
        if not path.is_file():
            return self.reply("Select X16_RULE_EVIDENCE.zip manually.")
        self.reply(self.world.load([path]))

    def browse(self):
        paths = filedialog.askopenfilenames(
            title="Select up to four experiment archives",
            filetypes=[("ZIP archives", "*.zip")],
        )
        if paths:
            self.tools.reset()
            try:
                self.reply(self.world.load(paths))
            except Exception as e:
                self.reply(str(e))

    def submit(self, msg):
        self.write("You", msg)
        try:
            response = self.tools.route(msg)
            if response is None:
                response = self.world.ask(msg)
                if response.startswith("I can inspect selected archives.") or (
                    self.world.lab
                    and response == self.world.lab.intro()
                    and msg.lower()
                    not in {"switch lab", "open switch lab", "start lab", "new machine"}
                ):
                    self.tools.ask_chat(msg)
                    return
            if not response:
                return
            if response.startswith("Verified report"):
                response = self.world.status() + "\n\n" + response
            self.reply(response)
        except Exception as e:
            self.world.report = None
            self.reply("I stopped. No new result is confirmed. " + str(e)[:220])

    def plan(self):
        request = self.entry.get().strip()
        if not request:
            return self.reply(
                "Choose Discover to learn a CSV change from examples or a description. For folder tasks choose Folder, type a request such as 'find duplicates and make a zip', then click Plan."
            )
        self.entry.delete(0, "end")
        self.submit("Plan " + request)

    def send(self):
        msg = self.entry.get().strip()
        self.entry.delete(0, "end")
        if msg:
            self.submit(msg)

    def dictate(self):
        if self.mic:
            return
        self.stop_voice()
        try:
            self.mic = speech(LISTEN)
        except OSError:
            return self.reply("Windows dictation is unavailable.")
        self.listen.config(state="disabled", text="Listening...")
        self.root.after(150, self.poll_mic)

    def poll_mic(self):
        if self.mic.poll() is None:
            self.root.after(150, self.poll_mic)
            return
        text = self.mic.stdout.read().decode("utf8", errors="replace").strip()
        self.mic = None
        self.listen.config(state="normal", text="Dictate")
        if text:
            self.entry.insert("end", text.rstrip("."))
        else:
            self.reply(
                "No speech was recognized. Check your Windows speech settings or type instead."
            )

    def close(self):
        self.tools.chat.close()
        self.stop_voice()
        if self.mic and self.mic.poll() is None:
            self.mic.terminate()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
