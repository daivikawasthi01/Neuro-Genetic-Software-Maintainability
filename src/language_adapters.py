"""Language-agnostic extraction of the structural and textual feature families.

Category C (evolutionary) is derived from commit metadata and is already
language-independent, so only Categories A and B need per-language handling.
Rather than integrating a separate parser per language -- radon and ast for
Python, JavaParser for Java, esprima for JavaScript -- every language is parsed
through tree-sitter, which exposes one API across its grammars. A language is
then described by a table naming the node types that stand for a class, a
method, a branch and a comment in that grammar.

Adding a language is a matter of writing that table, not of writing another
extractor. The feature names emitted here are identical to the ones produced by
the Python-specific collector in data_collector.py, so everything downstream --
preprocessing, the genetic search, the ablation masks -- is unchanged.

Where a construct does not exist in a language the corresponding metric
degenerates rather than failing: a language without inheritance yields a
depth of zero for every file. Such cases are recorded in LANGUAGE_NOTES so the
limitation can be reported rather than hidden.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

# --------------------------------------------------------------------------
# Per-language node-type tables
# --------------------------------------------------------------------------
# class     : declarations that introduce a type with members
# method    : callable definitions
# branch    : nodes that add a decision point, for cyclomatic complexity
# nesting   : nodes that open a nested scope, for nesting depth
# superclass: nodes holding base types, for depth of inheritance
# comment   : comment nodes
# doc       : how a documentation comment is recognised
# --------------------------------------------------------------------------

LANG_SPEC: dict[str, dict] = {
    "python": {
        "extensions": (".py",),
        "class": ("class_definition",),
        "method": ("function_definition",),
        "branch": ("if_statement", "elif_clause", "for_statement", "while_statement",
                   "except_clause", "conditional_expression", "boolean_operator",
                   "assert_statement", "with_statement"),
        "nesting": ("if_statement", "for_statement", "while_statement", "try_statement",
                    "with_statement", "except_clause"),
        "superclass": ("argument_list",),
        "comment": ("comment",),
        "doc": "string_start",
        "identifier": ("identifier",),
    },
    "java": {
        "extensions": (".java",),
        "class": ("class_declaration", "interface_declaration", "enum_declaration",
                  "record_declaration"),
        "method": ("method_declaration", "constructor_declaration"),
        "branch": ("if_statement", "for_statement", "enhanced_for_statement",
                   "while_statement", "do_statement", "switch_label", "catch_clause",
                   "ternary_expression", "binary_expression"),
        "nesting": ("if_statement", "for_statement", "enhanced_for_statement",
                    "while_statement", "do_statement", "try_statement", "catch_clause",
                    "switch_expression"),
        "superclass": ("superclass", "super_interfaces"),
        "comment": ("line_comment", "block_comment", "comment"),
        "doc": "/**",
        "identifier": ("identifier", "type_identifier"),
    },
    "typescript": {
        "extensions": (".ts", ".tsx"),
        "class": ("class_declaration", "interface_declaration", "enum_declaration",
                  "abstract_class_declaration"),
        "method": ("method_definition", "function_declaration", "arrow_function",
                   "function_expression"),
        "branch": ("if_statement", "for_statement", "for_in_statement", "while_statement",
                   "do_statement", "switch_case", "catch_clause", "ternary_expression",
                   "binary_expression"),
        "nesting": ("if_statement", "for_statement", "for_in_statement", "while_statement",
                    "do_statement", "try_statement", "catch_clause", "switch_statement"),
        "superclass": ("class_heritage", "extends_clause", "implements_clause"),
        "comment": ("comment",),
        "doc": "/**",
        "identifier": ("identifier", "type_identifier", "property_identifier"),
    },
    "c_sharp": {
        "extensions": (".cs",),
        "class": ("class_declaration", "interface_declaration", "struct_declaration",
                  "record_declaration", "enum_declaration"),
        "method": ("method_declaration", "constructor_declaration",
                   "local_function_statement"),
        "branch": ("if_statement", "for_statement", "for_each_statement",
                   "while_statement", "do_statement", "switch_section", "catch_clause",
                   "conditional_expression", "binary_expression"),
        "nesting": ("if_statement", "for_statement", "for_each_statement",
                    "while_statement", "do_statement", "try_statement", "catch_clause",
                    "switch_statement"),
        "superclass": ("base_list",),
        "comment": ("comment",),
        "doc": "///",
        "identifier": ("identifier",),
    },
}

# Metrics that do not carry their usual meaning in a given language, recorded so
# the limitation can be stated in the write-up instead of silently distorting a
# cross-language comparison.
LANGUAGE_NOTES: dict[str, str] = {
    "python": "Inheritance depth counts direct base classes; Python's flat idiom "
              "keeps it low relative to Java.",
    "typescript": "Interfaces and classes are both counted as types; arrow functions "
                  "are counted as methods, which inflates method counts relative to Java.",
    "c_sharp": "Properties are not counted as methods, so method counts run lower "
               "than an equivalent Java file.",
}

# Operator-like node types are counted as Halstead operators; identifiers and
# literals as operands. This is a structural approximation of the token-level
# definition, applied identically in every language so the values stay
# comparable across them.
_OPERAND_SUFFIXES = ("identifier", "literal", "number", "string", "true", "false", "null")


def language_for_path(path: str) -> str | None:
    """Return the language key whose extensions match this file, if any."""
    lowered = path.lower()
    for name, spec in LANG_SPEC.items():
        if lowered.endswith(spec["extensions"]):
            return name
    return None


@lru_cache(maxsize=8)
def _parser_for(language: str):
    """Build and cache a tree-sitter parser. Grammars load once per process."""
    from tree_sitter import Language, Parser
    if language == "python":
        import tree_sitter_python as mod
        lang = Language(mod.language())
    elif language == "java":
        import tree_sitter_java as mod
        lang = Language(mod.language())
    elif language == "typescript":
        import tree_sitter_typescript as mod
        lang = Language(mod.language_typescript())
    elif language == "c_sharp":
        import tree_sitter_c_sharp as mod
        lang = Language(mod.language())
    else:
        raise ValueError("no grammar registered for %r" % language)
    return Parser(lang)


def _walk(node):
    """Yield every node in the tree, depth first."""
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(current.children)


def _max_nesting(node, nesting_types: tuple, depth: int = 0) -> int:
    deepest = depth
    for child in node.children:
        child_depth = depth + (1 if child.type in nesting_types else 0)
        deepest = max(deepest, _max_nesting(child, nesting_types, child_depth))
    return deepest


def collect_structural_metrics(code: str, language: str) -> dict:
    """Category A for any supported language. Mirrors the Python-only collector."""
    spec = LANG_SPEC[language]
    try:
        tree = _parser_for(language).parse(code.encode("utf-8", errors="replace"))
    except Exception:
        return _zeroed_structural()

    root = tree.root_node
    classes, methods, branches = [], [], 0
    operators: Counter = Counter()
    operands: Counter = Counter()
    superclasses = 0

    class_types = tuple(spec["class"])
    method_types = tuple(spec["method"])
    branch_types = tuple(spec["branch"])
    super_types = tuple(spec["superclass"])

    for node in _walk(root):
        kind = node.type
        if kind in class_types:
            classes.append(node)
        elif kind in method_types:
            methods.append(node)
        if kind in branch_types:
            branches += 1
        if kind in super_types and node.parent is not None                 and node.parent.type in class_types:
            superclasses = max(superclasses, max(1, len(
                [c for c in node.children if c.is_named])))
        if not node.children:                       # leaf token
            text = node.text.decode("utf-8", errors="replace") if node.text else ""
            if kind.endswith(_OPERAND_SUFFIXES):
                operands[text] += 1
            elif text and not text.isspace():
                operators[kind] += 1

    n_methods = max(1, len(methods))
    complexity = (branches + len(methods)) / n_methods

    distinct = len(operators) + len(operands)
    total = sum(operators.values()) + sum(operands.values())
    volume = total * math.log2(distinct) if distinct > 1 and total else 0.0
    difficulty = ((len(operators) / 2) * (sum(operands.values()) / max(1, len(operands)))
                  if operands else 0.0)

    n_classes = max(1, len(classes))
    class_spans = [(c.start_byte, c.end_byte) for c in classes]
    methods_in_classes = sum(
        1 for m in methods
        if any(lo <= m.start_byte and m.end_byte <= hi for lo, hi in class_spans))
    methods_per_class = methods_in_classes / n_classes

    # Names referenced but not declared here: a coupling proxy, matching the
    # definition already used for Python.
    declared = {n.child_by_field_name("name").text
                for n in classes + methods
                if n.child_by_field_name("name") is not None}
    referenced = {n.text for n in _walk(root)
                  if n.type in spec["identifier"] and not n.children}

    return {
        "avg_cyclomatic_complexity": float(complexity),
        "halstead_volume": float(volume),
        "halstead_effort": float(volume * difficulty),
        "depth_of_inheritance_tree": float(superclasses),
        "number_of_methods_per_class": float(methods_per_class),
        "weighted_methods_per_class": float(methods_per_class * complexity),
        "nesting_depth": float(_max_nesting(root, tuple(spec["nesting"]))),
        "class_coupling": float(len(referenced - declared)),
    }


def collect_textual_metrics(code: str, language: str) -> dict:
    """Category B for any supported language."""
    spec = LANG_SPEC[language]
    lines = code.split("\n")
    total_lines = len(lines)
    if not total_lines:
        return _zeroed_textual()

    blank = sum(1 for line in lines if not line.strip())
    try:
        tree = _parser_for(language).parse(code.encode("utf-8", errors="replace"))
        comment_types = tuple(spec["comment"])
        comment_nodes = [n for n in _walk(tree.root_node) if n.type in comment_types]
        comment_lines = sum(n.end_point[0] - n.start_point[0] + 1 for n in comment_nodes)
        identifiers = {n.text.decode("utf-8", errors="replace")
                       for n in _walk(tree.root_node)
                       if n.type in spec["identifier"] and not n.children and n.text}
        doc_marker = spec["doc"]
        has_doc = (any(doc_marker in (n.text or b"").decode("utf-8", errors="replace")
                       for n in comment_nodes)
                   if doc_marker != "string_start"
                   else ('"""' in code or "'''" in code))
    except Exception:
        comment_lines, identifiers, has_doc = 0, set(), False

    non_empty = [line.strip() for line in lines if line.strip()]
    duplicated = 0
    if non_empty:
        counts = Counter(non_empty)
        duplicated = sum(v - 1 for v in counts.values() if v > 1)

    return {
        "comment_density": comment_lines / total_lines,
        "whitespace_ratio": blank / total_lines,
        "docstring_presence": 1.0 if has_doc else 0.0,
        "avg_identifier_length": (sum(len(i) for i in identifiers) / len(identifiers)
                                  if identifiers else 0.0),
        "code_duplication_pct": duplicated / len(non_empty) if non_empty else 0.0,
    }


def _zeroed_structural() -> dict:
    return {k: 0.0 for k in (
        "avg_cyclomatic_complexity", "halstead_volume", "halstead_effort",
        "depth_of_inheritance_tree", "number_of_methods_per_class",
        "weighted_methods_per_class", "nesting_depth", "class_coupling")}


def _zeroed_textual() -> dict:
    return {k: 0.0 for k in (
        "comment_density", "whitespace_ratio", "docstring_presence",
        "avg_identifier_length", "code_duplication_pct")}


def collect_all(code: str, language: str) -> dict:
    """Categories A and B together, for one file."""
    return {**collect_structural_metrics(code, language),
            **collect_textual_metrics(code, language)}
