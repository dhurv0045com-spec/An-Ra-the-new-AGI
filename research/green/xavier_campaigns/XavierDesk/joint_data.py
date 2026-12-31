"""Single-skill utterances only. Multi-skill evaluations are created separately."""

import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
LABELS = (
    "inventory",
    "duplicates",
    "sorted",
    "unique",
    "archive",
    "summary",
    "navigate",
    "unsupported",
)
NAMES = (
    "CSV inventory",
    "duplicate report",
    "all copies grouped by type",
    "one copy per distinct file",
    "ZIP of all source files",
    "size and type summary",
    "simulated robot trace",
    "unavailable",
)
ACTIONS = (
    "scan",
    "hash",
    "stream",
    "inventory",
    "duplicates",
    "sorted",
    "unique",
    "archive",
    "summary",
    "navigate",
)
EFFECTS = (0, 1, 1, 2, 3, 4, 5, 6, 7, 8)


def training():
    examples = [
        "make an inventory|list all the files|make a CSV of filenames|give me a file list|create a spreadsheet of files|export an inventory|catalog the folder|list every filename|produce a csv inventory|build a file catalog|make a manifest|inventory",
        "find duplicate files|list duplicates|write a duplicate report|detect repeated content|report identical files|show matching files|check for duplicates|identify duplicate copies|show which files are identical|flag repeated files|find dupes|duplicates",
        "group copies by type|organize copies|sort all the files into folders|copy files by extension|organise copies by type|categorize copies into folders|sort copies|group the files by kind|make organized copies|make a sorted copy of everything|organize the files|separate copies by format",
        "make unique copies|deduplicate copies|keep one copy of each file|copy distinct files|copy each unique file once|make a deduplicated folder|make a folder without duplicates|create a unique set|save one of each|copy without repeats|make duplicate-free copies|one copy per unique file|retain a single instance per group|save one file per duplicate group|keep a single representative of identical files|make copies with repeats removed|collect one exemplar of each distinct file",
        "zip the folder|make an archive|compress the files|make a zip|put everything into a zip file|archive my files|pack the source files|create a compressed archive|zip the originals|put all the files into an archive|compress everything|bundle the files as a zip",
        "summarize the folder|show disk usage|report sizes|break down file types|make a size report|summarize file sizes|show space used by each type|total the bytes|count files by type|folder overview|show how much space files use|give me a summary",
        "reach 9|move the robot to 2|get to position 3|navigate to 4|take the robot to 8|reach position 6|move to 10|go to 1|drive to 0|send the robot to 5|reach 7|navigate to position 2",
        "open my browser|write a poem|send an email|what time is it|translate this text|rename files|delete the files|run a script|sort by date|edit the contents|what is a zip file|download a file|play music|back up to the cloud|resize photos|change my password|clear the folder|how are you|book flights|open this link|install software",
    ]
    return [
        (prefix + phrase, i)
        for i, group in enumerate(examples)
        for phrase in group.split("|")
        for prefix in ("", "please ", "could you ", "i need you to ")
    ]


def clauses(text):
    text = text.lower().strip().strip(".?!").replace("’", "'")
    if len(text) > 360 or re.search(
        r"\b(delete|remove|rename|overwrite|erase|trash|upload|email|move files|send files|replace|except|ignore|never|don't|avoid|skip|not|only|excluding|password|download|execute|run|shell|instead|subfolders?|recursive|after|before)\b|[\\/:<>]",
        text,
    ):
        raise ValueError(
            "I cannot safely plan that request. Specify supported outputs for the whole selected folder, without deletions or filters."
        )
    parts = [
        s.strip()
        for s in re.split(r"\s*(?:[,;+]|\b(?:and then|then|also|and|plus)\b)\s*", text)
        if s.strip()
    ]
    if not 1 <= len(parts) <= 7:
        raise ValueError(
            "Use one to seven short requests separated by 'and' or 'then'."
        )
    return parts
