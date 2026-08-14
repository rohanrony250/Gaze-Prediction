#!/usr/bin/env python3
"""Write a generated table body as a LaTeX macro definition.

A file that is \\input directly inside a tabular breaks the following \\midrule
("Misplaced \\noalign") because the row terminator sits at a file boundary. Defining a macro in
the preamble and calling it inside the tabular avoids the boundary entirely.
"""
import os
import re

OUT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "..", "chapters", "generated"))


def macro_name(stem):
    """dataset_rows_agg -> \\genDatasetRowsAgg (LaTeX names may only contain letters)."""
    return "gen" + "".join(w.capitalize() for w in re.split(r"[_\W]+", stem) if w)


def write(stem, body):
    os.makedirs(OUT, exist_ok=True)
    name = macro_name(stem)
    with open(os.path.join(OUT, f"{stem}.tex"), "w") as f:
        f.write(f"\\newcommand{{\\{name}}}{{%\n{body.rstrip()}%\n}}\n")
    print(f"  -> {stem}.tex  (\\{name})")
    return name
