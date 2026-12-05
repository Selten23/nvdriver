#!/usr/bin/env python3
"""Gate the root-object pins (`-u <symbol>`) the kernel and guest linkers need.

The Rust static libraries are linked into `*_o_binary` relocatable objects with
`--whole-archive --gc-sections` and `-C lto=fat`, and the C side is linked in
only later.  A symbol that the C side calls is therefore kept in the Rust object
*only* by an explicit `-u <symbol>` on that link line.  Two failures have
reached modpost in this repository and both are detectable from the sources:

  A. a pin names a symbol the tree does not define, which is what a rename
     leaves behind (the pin said `nv_rs_sysmem_pool_pop` after the sources had
     become `nv_rs_sysmem_pool_pop_batch`, and `nv_rs_uvm_iface_memory_alloc_sys`
     where this tree defines `nv_rs_uvm_iface_memory_alloc_sys_checked`);
  B. a `nv_rs_*` symbol defined in the Rust kernel sources and used by the
     kernel C sources has lost its pin (the private rule
     `private override LD += -u nv_rs_gp107_runtime_quarantined`, which upstream
     does not carry: a "take their side of the Makefile" resolution drops it and
     only modpost notices).

Rule A walks every declared pin against the tree.  Rule B checks the reverse
direction for the kernel module.  Only *definitions* count on the Rust side
(an `unsafe extern "C" { fn ... }` declaration is not one) and only *uses*
count on the C side (a prototype is not one, and a C definition makes the symbol
C-provided, so no Rust pin is owed for it).

Read-only, standard library only.  Exit 0 when every pin resolves and no
referenced Rust export is unpinned; 1 with the offending symbols listed.

usage: check_root_object_pins.py [--root DIR] [--verbose]
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# Pin sites always scanned, even when the glob below would already find them.
EXPLICIT_PIN_FILES = ("src/nvidia/Makefile", "tools/vm/build_guest_test.sh")
# "A reasonable glob" for the rest: build files that can carry an ld line.
PIN_GLOBS = ("**/Makefile", "**/Makefile.*", "**/*.mk", "**/*.sh")
# `reports/` holds archived build logs and checkpoint copies of whole old trees
# (reports/checkpoints/...), i.e. history rather than pins of the current build.
# The checker and its test spell pin-shaped strings in their own text, so they
# are skipped too.
SKIP_DIRS = {".git", "target", "node_modules", "reports", "checkpoints", "__pycache__"}
SKIP_FILES = {"tools/check_root_object_pins.py", "tools/vm/test_root_object_pins.py"}
SOURCE_SUFFIXES = (".rs", ".c", ".h", ".S", ".s")
KERNEL_C_DIRS = ("kernel-open/nvidia",)  # C side of the pinned `nv_rs_kernel` object
# The kernel module's C sources are linked against the object built by this
# Makefile, so its `-u` lines are the ones that must carry the kernel's
# C-called Rust exports.  tools/vm/build_guest_test.sh builds a *different*
# object (the guest test module) and is a separate link: it is covered by
# rule A, but its pins cannot keep a kernel symbol alive.  That distinction is
# exactly what the lost `-u nv_rs_gp107_runtime_quarantined` failed on.
KERNEL_PIN_FILES = ("src/nvidia/Makefile",)

FOREACH_RE = re.compile(r"\$\(foreach\s+(\w+)\s*,")
FOREACH_PIN_RE = re.compile(r"-u\s+([A-Za-z_]\w*)\$\((\w+)\)")
LITERAL_PIN_RE = re.compile(r"(?<![\w$()-])-u\s+([A-Za-z_][\w]*)")
RUST_FN_RE = re.compile(r"\bfn\s+([A-Za-z_]\w*)\s*[(<]")
RUST_STATIC_RE = re.compile(r"\bstatic\s+(?:mut\s+)?([A-Za-z_]\w*)\s*:")
RUST_EXPORT_NAME_RE = re.compile(r'export_name\s*=\s*"([A-Za-z_]\w*)"')
C_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
C_STATEMENT_END = ";{}"
C_KEYWORDS = {
    "return", "if", "else", "while", "for", "switch", "case", "sizeof", "do",
    "goto", "break", "continue", "extern", "static", "inline", "const",
    "volatile", "unsigned", "signed", "struct", "union", "enum", "typedef",
    "void", "char", "short", "int", "long", "float", "double", "bool", "u8",
    "u16", "u32", "u64", "s8", "s16", "s32", "s64", "size_t", "ssize_t",
    "loff_t", "dma_addr_t", "phys_addr_t", "gfp_t", "ktime_t",
}


def skipped(path: Path) -> bool:
    return any(part in SKIP_DIRS for part in path.parts)


def repo_files(root: Path, suffixes=None, globs=None):
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_path = path.relative_to(root)
        if skipped(rel_path.parent):
            continue
        rel = rel_path.as_posix()
        if rel in SKIP_FILES:
            continue
        if suffixes is not None and path.suffix.lower() not in suffixes:
            continue
        if globs is not None and not any(path.match(g) for g in globs):
            continue
        yield path, rel


def collect_pins(root: Path):
    """symbol -> list of (relative path, line number, how it is pinned)."""
    pins: dict[str, list[tuple[str, int, str]]] = {}
    candidates, seen = [], set()
    for rel in EXPLICIT_PIN_FILES:
        path = root / rel
        if path.is_file():
            candidates.append((path, rel))
            seen.add(rel)
    for path, rel in repo_files(root, globs=PIN_GLOBS):
        if rel not in seen:
            candidates.append((path, rel))
    for path, rel in candidates:
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), 1):
            if "-u " not in line and "-u\t" not in line:
                continue
            # `$(foreach name,<names>,-u <prefix>$(name))`
            for prefix, var in FOREACH_PIN_RE.findall(line):
                m = FOREACH_RE.search(line)
                if not m or m.group(1) != var:
                    continue
                body = line[m.end():]
                pin_at = body.find("-u ")
                if pin_at < 0:
                    continue
                names = body[: body.rfind(",", 0, pin_at)].split()
                for name in names:
                    pins.setdefault(prefix + name, []).append(
                        (rel, lineno, f"$(foreach {var}) -> -u {prefix}$({var})")
                    )
            # Literal `-u <symbol>`: `private override LD += ...`, `LD := ...`,
            # the plain guest ld line, and the audit link lines.
            for sym in LITERAL_PIN_RE.findall(FOREACH_PIN_RE.sub(" ", line)):
                pins.setdefault(sym, []).append((rel, lineno, "literal -u"))
    return pins


def rust_symbol_is_definition(text: str, at: int) -> bool:
    """True when the Rust item whose name starts at `at` has a body/value.

    Scans for the first *top-level* `{` (a body), `=` (an initialiser) or `;`
    (a statement end) after the name, ignoring brackets, so the semicolon of an
    array type such as `[u32; CONSTANT_WORDS]` does not look like a statement
    end.  Inside an `unsafe extern "C" { ... }` block only the `;` form occurs,
    so those declarations are excluded.
    """
    depth = 0
    for i in range(at, min(len(text), at + 6000)):
        ch = text[i]
        if ch in "([{<":
            if ch == "{" and depth == 0:
                return True
            depth += 1
        elif ch in ")]}>":
            if depth > 0:
                depth -= 1
        elif depth == 0:
            if ch in ";=":
                return ch == "="
    return False


def lines_with_offsets(text: str):
    """(line number, line text, byte offset of the line start) for `text`."""
    offset = 0
    for lineno, line in enumerate(text.splitlines(keepends=True), 1):
        yield lineno, line, offset
        offset += len(line)


def rust_definitions(root: Path):
    """symbol -> (relative path, line number) for names *defined* in Rust."""
    out: dict[str, tuple[str, int]] = {}
    for path, rel in repo_files(root, suffixes=(".rs",)):
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line, base in lines_with_offsets(text):
            for rex in (RUST_FN_RE, RUST_STATIC_RE):
                for m in rex.finditer(line):
                    at = base + m.start() + m.group(0).index(m.group(1))
                    if rust_symbol_is_definition(text, at):
                        out.setdefault(m.group(1), (rel, lineno))
            for sym in RUST_EXPORT_NAME_RE.findall(line):
                out.setdefault(sym, (rel, lineno))
    return out


def c_definition_span(text: str, at: int):
    """If `name(` at `at` is a C function definition, return its span end."""
    i = text.find("(", at)
    if i < 0:
        return None
    depth = 0
    for j in range(i, min(len(text), i + 4000)):
        ch = text[j]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                k = j + 1
                while k < len(text) and text[k] in " \t\r\n":
                    k += 1
                return k if k < len(text) and text[k] == "{" else None
        elif ch == ";" and depth == 1:
            return None
    return None


def c_symbol_is_declaration(text: str, at: int) -> bool:
    """True when `name(` at `at` is a prototype, not a use.

    A prototype is a statement that ends right after the closing parenthesis and
    whose leading tokens are a type (`u32 name(...);`, `void name(...);`,
    `extern u32 name(...);`).  A call at that position either has nothing but
    whitespace before it (`name(...);`) or a keyword such as `return`, or an
    operator (`= name(...)`, `(name(...)`, `, name(...)`), so it is not a
    prototype.
    """
    j = text.find("(", at)
    if j < 0:
        return False
    depth = 0
    for k in range(j, min(len(text), j + 4000)):
        ch = text[k]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                n = k + 1
                while n < len(text) and text[n] in " \t\r\n":
                    n += 1
                if n >= len(text) or text[n] != ";":
                    return False
                start = max(text.rfind(c, 0, at) for c in C_STATEMENT_END) + 1
                head = text[start:at].strip()
                if not head:
                    return False  # `name(...);` as a statement is a call
                tokens = re.findall(r"[A-Za-z_]\w*", head)
                if any(t in C_KEYWORDS for t in tokens):
                    return False  # `return name(...);` and friends are calls
                return True
    return False


def scan_c(root: Path):
    """(definitions, uses) over the C sources, each symbol -> (path, line)."""
    defs: dict[str, tuple[str, int]] = {}
    uses: dict[str, tuple[str, int]] = {}
    for path, rel in repo_files(root, suffixes=(".c", ".h")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line, base in lines_with_offsets(text):
            for m in C_CALL_RE.finditer(line):
                sym, at = m.group(1), base + m.start()
                if c_definition_span(text, at) is not None:
                    defs.setdefault(sym, (rel, lineno))
                elif not c_symbol_is_declaration(text, at):
                    uses.setdefault(sym, (rel, lineno))
    return defs, uses


NV_RS_WORD_RE = re.compile(r"\bnv_rs_[A-Za-z0-9_]+\b")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    if not (root / "src/nvidia/Makefile").is_file():
        print(f"not a nvdriver tree: {root}", file=sys.stderr)
        return 2

    pins = collect_pins(root)
    kernel_pins = {
        sym
        for sym, sites in pins.items()
        if any(f in KERNEL_PIN_FILES for f, _, _ in sites)
    }
    rust_defs = rust_definitions(root)
    c_defs, c_uses = scan_c(root)

    missing = sorted(s for s in pins if s not in rust_defs and s not in c_defs)
    referenced = sorted(
        s
        for s in set(c_uses) & set(rust_defs)
        if s.startswith("nv_rs_") and s not in kernel_pins and s not in c_defs
    )

    print(f"root-object pin gate: {root}")
    print(f"  pinned symbols: {len(pins)} ({len(kernel_pins)} from {', '.join(KERNEL_PIN_FILES)})")
    print(f"  Rust-defined nv_rs_* symbols used by the kernel C side: "
          f"{len([s for s in set(c_uses) & set(rust_defs) if s.startswith('nv_rs_')])}")
    for sym in missing:
        sites = ", ".join(f"{f}:{n}" for f, n, _ in pins[sym])
        print(f"  MISSING DEFINITION: {sym}  pinned at {sites}", file=sys.stderr)
    for sym in referenced:
        f, n = c_uses[sym]
        print(
            f"  UNPINNED EXPORT: {sym}  used at {f}:{n}, "
            f"no -u pin in {', '.join(KERNEL_PIN_FILES)}",
            file=sys.stderr,
        )
    if args.verbose:
        for sym in sorted(pins):
            if sym in rust_defs:
                f, n = rust_defs[sym]
                kind = "Rust"
            elif sym in c_defs:
                f, n = c_defs[sym]
                kind = "C"
            else:
                f, n, kind = "-", 0, "NO DEFINITION"
            print(f"  {sym:<52} {kind:<13} {f}:{n}")

    if missing or referenced:
        print(
            f"FAIL: {len(missing)} pinned symbol(s) without a definition, "
            f"{len(referenced)} used nv_rs_* export(s) without a pin",
            file=sys.stderr,
        )
        return 1
    print(
        f"PASS: every one of the {len(pins)} pinned symbols is defined in the "
        "tree, and every nv_rs_* symbol the kernel C side uses is pinned"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
