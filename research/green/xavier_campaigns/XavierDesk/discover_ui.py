"""Desktop form for using observed examples or plain instructions."""

import csv
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk


def show(tools):
    if tools.busy:
        return tools.app.reply("Let me finish this operation first.")
    parent = tools.app.root
    win = tk.Toplevel(parent)
    win.title("Xavier   /   Discover tools")
    win.minsize(715, 540)
    win.transient(parent)
    win.configure(bg="#102532")
    body = tk.Frame(win, bg="#102532")
    body.pack(fill="both", expand=True, padx=24, pady=16)
    body.columnconfigure(0, weight=1)
    body.columnconfigure(1, weight=1)

    def label(s, row, large=False):
        widget = tk.Label(
            body,
            text=s,
            font=("Segoe UI", 16 if large else 10, "bold"),
            fg="#7BE8D0" if large else "white",
            bg="#102532",
            anchor="w",
        )
        widget.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(7, 4))
        return widget

    def field(row, col=0):
        e = tk.Entry(body, font=("Segoe UI", 11))
        e.grid(row=row, column=col, padx=(0, 6), pady=3, ipady=3, sticky="ew")
        return e

    def button(title, fn, row, col):
        tk.Button(
            body,
            text=title,
            command=fn,
            bg="#7BE8D0",
            fg="#102532",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            pady=6,
        ).grid(row=row, column=col, sticky="ew", padx=(0, 6))

    label("Teach a column change", 0, True)
    label("1   Choose a UTF-8 CSV and a column. Only the new copy changes.", 1)
    selection = tk.StringVar()
    combo = ttk.Combobox(body, state="readonly", font=("Segoe UI", 11))
    combo.grid(row=3, column=1, sticky="ew", padx=(0, 6))
    label(
        "2   Describe the change OR enter two to five examples. Examples take priority.",
        4,
    )
    goal = field(5)
    goal.grid(columnspan=2)
    label(
        "Before                                                                   After",
        6,
    )
    pairs = [(field(r), field(r, 1)) for r in range(7, 12)]
    label(
        "3   Optional follow-up on the new CSV, such as 'make a ZIP and an inventory'",
        12,
    )
    finish = field(13)
    finish.grid(columnspan=2)
    label("No file selected", 14)

    def status_msg(s):
        next(w for w in body.grid_slaves(row=14)).config(text=s[:70])

    def load(path, demo=False):
        if not path:
            return
        try:
            path = Path(path)
            if path.stat().st_size > 2_000_000:
                raise ValueError("Choose a CSV smaller than 2 MB.")
            with path.open(encoding="utf-8-sig", newline="") as f:
                header = next(csv.reader(f))
            if not header or len(set(header)) != len(header):
                raise ValueError("Choose a CSV with distinct column names.")
            selection.set(str(path))
            combo["values"] = header
            combo.current(0)
            status_msg(path.name)
            for a, b in pairs:
                a.delete(0, "end")
                b.delete(0, "end")
            goal.delete(0, "end")
            finish.delete(0, "end")
            if demo:
                for (a, b), (before, after) in zip(
                    pairs,
                    [
                        ("  Moon BASE  ", "moon-base"),
                        ("Rain Day", "rain-day"),
                        ("  MARS 7 ", "mars-7"),
                    ],
                ):
                    a.insert(0, before)
                    b.insert(0, after)
                finish.insert(0, "make an inventory and create a ZIP")
        except Exception as e:
            messagebox.showerror("CSV", str(e), parent=win)

    def submit():
        data = [(a.get(), b.get()) for a, b in pairs if a.get() or b.get()]
        if (
            not selection.get()
            or (not goal.get().strip() and not data)
            or len(data) == 1
        ):
            return status_msg(
                "Choose a file and enter a goal or at least two example pairs."
            )
        info = dict(
            mode="discover",
            file=selection.get(),
            column=combo.get(),
            pairs=data,
            finish=finish.get().strip(),
        )
        text = goal.get().strip() if not data else "Learn from examples"
        win.destroy()
        tools.discover_request(text, info)

    button(
        "Select CSV",
        lambda: load(
            filedialog.askopenfilename(parent=win, filetypes=[("CSV", "*.csv")])
        ),
        2,
        0,
    )
    button(
        "Load demo",
        lambda: load(Path(__file__).parent / "Sample" / "products.csv", True),
        2,
        1,
    )
    label("Selected column  →", 3).grid_configure(columnspan=1)
    button("Cancel", win.destroy, 15, 0)
    button("Discover and preview", submit, 15, 1)
    win.update_idletasks()
    win.geometry(f"{max(745, win.winfo_reqwidth())}x{max(550, win.winfo_reqheight())}")
    win.grab_set()
    return win
