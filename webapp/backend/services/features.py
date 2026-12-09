"""The 19 original features: names, categories and plain-language descriptions."""
from __future__ import annotations

from src.constants import CATEGORY_A_STRUCTURAL, CATEGORY_B_TEXTUAL, CATEGORY_C_EVOLUTIONARY
from src.process_metrics import CONTEXT_FEATURES, PROCESS_FEATURES

ORIG19 = (CATEGORY_A_STRUCTURAL + CATEGORY_B_TEXTUAL
          + [c for c in CATEGORY_C_EVOLUTIONARY if c not in PROCESS_FEATURES + CONTEXT_FEATURES])
assert len(ORIG19) == 19, ORIG19

CATEGORY = {**{f: "A" for f in CATEGORY_A_STRUCTURAL}, **{f: "B" for f in CATEGORY_B_TEXTUAL},
            **{f: "C" for f in ORIG19 if f not in CATEGORY_A_STRUCTURAL + CATEGORY_B_TEXTUAL}}
CATEGORY_NAMES = {"A": "Structural", "B": "Textual", "C": "Evolutionary"}

LABEL = {
    "avg_cyclomatic_complexity": "Cyclomatic complexity",
    "halstead_volume": "Halstead volume",
    "halstead_effort": "Halstead effort",
    "depth_of_inheritance_tree": "Inheritance depth",
    "number_of_methods_per_class": "Methods per class",
    "weighted_methods_per_class": "Weighted methods / class",
    "nesting_depth": "Nesting depth",
    "class_coupling": "Class coupling",
    "comment_density": "Comment density",
    "whitespace_ratio": "Whitespace ratio",
    "docstring_presence": "Docstring presence",
    "avg_identifier_length": "Identifier length",
    "code_duplication_pct": "Code duplication %",
    "commit_frequency": "Commit count (all time)",
    "author_count": "Author count",
    "bug_fix_ratio": "Bug-fix ratio",
    "code_age_days": "Code age (days)",
    "code_churn": "Code churn (lines)",
    "added_deleted_ratio": "Added / deleted ratio",
}

DESCRIPTION = {
    "avg_cyclomatic_complexity": "Average number of independent paths through each function.",
    "halstead_volume": "Size of the code measured in operators and operands.",
    "halstead_effort": "Estimated mental effort to write or understand the code.",
    "depth_of_inheritance_tree": "How deep the class hierarchy goes.",
    "number_of_methods_per_class": "Average number of methods in each class.",
    "weighted_methods_per_class": "Sum of method complexities per class.",
    "nesting_depth": "Deepest level of nested blocks.",
    "class_coupling": "Number of other classes or modules this file depends on.",
    "comment_density": "Share of lines that are comments.",
    "whitespace_ratio": "Share of blank space in the file.",
    "docstring_presence": "Share of functions and classes that are documented.",
    "avg_identifier_length": "Average length of names (variables, functions).",
    "code_duplication_pct": "Share of repeated lines within the file.",
    "commit_frequency": "Commits that touched the file before the snapshot.",
    "author_count": "Distinct people who changed the file.",
    "bug_fix_ratio": "Share of past commits whose message mentions a fix or bug.",
    "code_age_days": "Days since the file's first commit.",
    "code_churn": "Lines added plus deleted over the file's history.",
    "added_deleted_ratio": "Lines added divided by lines deleted.",
}


def feature_info() -> list[dict]:
    return [{"name": f, "label": LABEL[f], "category": CATEGORY[f],
             "category_name": CATEGORY_NAMES[CATEGORY[f]], "description": DESCRIPTION[f]}
            for f in ORIG19]
