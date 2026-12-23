"""Non-executing, command-scoped extraction of shell file-write sinks.

This is intentionally a focused lexer rather than a complete Bash parser.  It
keeps command/list/pipeline ownership, quoting, and redirections separate so a
path used by one command cannot become the destination of another command.
Unsupported expansion in a proven write destination is reported as unknown;
callers can fail closed at the approval boundary.

What it does and does not claim
-------------------------------
The unit of attribution is one simple command inside one list/pipeline/compound
expression, not the command string.  ``;``, newlines, ``&&``/``||``/``&``,
``|``/``|&``, ``( )``, ``{ }`` all end the current unit, so

    printf evidence | tee /tmp/evidence
    cat ~/.ssh/config

yields one sink (``tee`` -> ``/tmp/evidence``).  The later ``cat`` contributes
no sink: a read path is not a write destination.  Same for
``cat ~/.ssh/config > /tmp/evidence`` (the sink is ``/tmp/evidence``), for a
``cp``/``sed`` source operand, and for ``<``, ``<<``, ``<<<``, ``>&``/``<&``
(input/fd operations).

Sinks are collected per command, and only for commands whose write destination
is recoverable from arguments alone: ``tee`` (every non-option operand),
``cp``/``mv``/``install`` (the final operand or ``-t``/``--target-directory``,
plus every operand for ``install -d``), and ``sed``/``perl``/``ruby`` in
in-place mode (``-i``/``--in-place`` targets, skipping the program operand).
Output redirections (``>``, ``>>``, ``>|``, ``&>``, ``&>>``, ``<>``, including
``2>``-style fd prefixes) are sinks for whichever command owns them.
``command``/``exec``/``nohup``/``setsid``/``time``/``sudo``/``env`` prefixes are
unwrapped and their assignments joined into the same scope; ``sudo``/``env``
consume their own options, the other five only skip the bare keyword word, so
``time -p tee …`` or ``nohup -q tee …`` leave the flag as the command word and
yield nothing.  ``nice``/``timeout``/``stdbuf`` are not wrapper words at all.

Known limits (deliberate, documented rather than guessed):

- A parameter is resolved only from a literal same-scope assignment
  (``DEST=/tmp/x; tee "$DEST"``) and only within the units that share that
  assignment's scope; ``$HOME``/``$HERMES_HOME`` are kept symbolic so the
  downstream path matcher can still recognise them.  Anything else — command
  substitution, backticks, ``${...}`` forms the resolver cannot prove, or a
  variable assigned in an outer/parallel scope — is yielded with
  ``expandable=True``, and the caller fails closed.
- Writing through a wrapper the lexer does not model — ``xargs``, ``find
  -exec``, ``eval``, or an interpreter script (``python -c "open(...).write"``)
  — produces no sink here.  ``bash -c``/``sh -c`` payloads and interpreter
  ``-e``/``-c`` scripts are gated by the separate shell-``-c``/heredoc and
  interpreter rules, but ``xargs``/``find -exec``/``eval`` are NOT covered
  anywhere: a sensitive write behind one of those wrappers is not detected.
  Widening this lexer to unwrap them is a known gap, not a design choice.
- Shell keywords are not separators.  ``do``, ``then``, ``else``, ``elif``,
  ``while``, ``until``, and ``!`` are lexed as ordinary words, so they become
  the command word of their own unit and hide the command that follows them in
  the same unit: ``for f in a; do tee ~/.bashrc; done`` and
  ``if true; then tee ~/.bashrc; fi`` yield no sink, while the newline spelling
  (``then``/``do`` alone on its unit) does.  Function bodies inherit this.
- ``>&`` is in the fd-duplication set, so ``printf x >& /etc/hosts`` — a real
  overwrite in Bash — yields no sink.  ``&>``/``&>>``/``>``/``>>``/``>|``/``<>``
  are sinks.
- A wholly single-quoted operand keeps its literal ``$``/``~`` text and is
  prefixed with ``./`` so ``tee '$HOME/x'`` is treated as a relative filename
  rather than a home expansion.
- Malformed input never silently drops a write: an unterminated quote, a
  redirection operator with no target, or a trailing backslash sets
  ``malformed``, and once a writer has been seen the traversal ends with an
  ``ambiguous=True`` sink so the caller can fail closed.  A malformed operand
  that still resolves (``> '/etc/hosts`` with no closing quote) keeps its
  concrete path instead — the specific sink is yielded first and wins.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterator


_CONTROL_OPERATORS = {";", "\n", "&", "&&", "|", "||", "|&", "(", ")", "{", "}"}
_REDIRECTION_OPERATORS = {">", ">>", ">|", "&>", "&>>", "<>", "<", "<<", "<<<", ">&", "<&"}
_OUTPUT_REDIRECTIONS = {">", ">>", ">|", "&>", "&>>", "<>"}
_WRAPPERS = {"command", "exec", "nohup", "setsid", "time"}
_ASSIGNMENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=(.*)", re.DOTALL)
_PARAMETER_RE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


@dataclass(frozen=True)
class ShellWord:
    value: str
    raw: str
    expandable: bool


@dataclass(frozen=True)
class ShellWriteSink:
    operation: str
    target: str | None
    expandable: bool = False
    ambiguous: bool = False


@dataclass(frozen=True)
class _Token:
    kind: str
    value: str
    raw: str
    expandable: bool = False


@dataclass(frozen=True)
class _Unit:
    tokens: tuple[_Token, ...]
    before: str | None
    after: str | None


@dataclass(frozen=True)
class _Lexed:
    tokens: tuple[_Token, ...]
    nested_scripts: tuple[str, ...]
    malformed: bool


def _scan_command_substitution(command: str, start: int) -> tuple[int | None, str | None]:
    depth = 1
    quote: str | None = None
    index = start + 2
    while index < len(command):
        char = command[index]
        if quote == "'":
            if char == "'":
                quote = None
            index += 1
            continue
        if quote == '"':
            if char == "\\" and index + 1 < len(command):
                index += 2
                continue
            if char == '"':
                quote = None
                index += 1
                continue
            if command.startswith("$(", index):
                depth += 1
                index += 2
                continue
            if char == ")":
                depth -= 1
                if depth == 0:
                    return index + 1, command[start + 2:index]
            index += 1
            continue
        if char in {"'", '"'}:
            quote = char
            index += 1
            continue
        if char == "\\" and index + 1 < len(command):
            index += 2
            continue
        if command.startswith("$(", index):
            depth += 1
            index += 2
            continue
        if char == ")":
            depth -= 1
            if depth == 0:
                return index + 1, command[start + 2:index]
        index += 1
    return None, None


def _scan_backticks(command: str, start: int) -> tuple[int | None, str | None]:
    index = start + 1
    while index < len(command):
        if command[index] == "\\" and index + 1 < len(command):
            index += 2
            continue
        if command[index] == "`":
            return index + 1, command[start + 1:index]
        index += 1
    return None, None


def _operator_at(command: str, index: int) -> str | None:
    for operator in ("&>>", "<<<", "&&", "||", "|&", ">>", ">|", "&>", "<>", "<<", ">&", "<&"):
        if command.startswith(operator, index):
            return operator
    if command[index] in ";&|(){}><":
        return command[index]
    return None


def _lex(command: str) -> _Lexed:
    tokens: list[_Token] = []
    nested: list[str] = []
    malformed = False
    index = 0

    while index < len(command):
        char = command[index]
        if char in " \t\r":
            index += 1
            continue
        if char == "\n":
            tokens.append(_Token("op", "\n", "\n"))
            index += 1
            continue
        if char == "#" and (index == 0 or command[index - 1].isspace()):
            while index < len(command) and command[index] != "\n":
                index += 1
            continue
        operator = _operator_at(command, index)
        if operator:
            tokens.append(_Token("op", operator, operator))
            index += len(operator)
            continue

        start = index
        value: list[str] = []
        expandable = False
        while index < len(command):
            char = command[index]
            if char.isspace() or _operator_at(command, index):
                break
            if char == "\\":
                if index + 1 >= len(command):
                    malformed = True
                    index += 1
                    break
                value.append(command[index + 1])
                index += 2
                continue
            if char == "'":
                end = command.find("'", index + 1)
                if end < 0:
                    malformed = True
                    value.append(command[index + 1:])
                    index = len(command)
                    break
                value.append(command[index + 1:end])
                index = end + 1
                continue
            if char == '"':
                index += 1
                closed = False
                while index < len(command):
                    char = command[index]
                    if char == '"':
                        closed = True
                        index += 1
                        break
                    if char == "\\" and index + 1 < len(command):
                        value.append(command[index + 1])
                        index += 2
                        continue
                    if command.startswith("$(", index):
                        end, script = _scan_command_substitution(command, index)
                        expandable = True
                        if end is None:
                            malformed = True
                            value.append(command[index:])
                            index = len(command)
                            break
                        value.append(command[index:end])
                        nested.append(script or "")
                        index = end
                        continue
                    if char == "`":
                        end, script = _scan_backticks(command, index)
                        expandable = True
                        if end is None:
                            malformed = True
                            value.append(command[index:])
                            index = len(command)
                            break
                        value.append(command[index:end])
                        nested.append(script or "")
                        index = end
                        continue
                    if char == "$":
                        expandable = True
                    value.append(char)
                    index += 1
                if not closed:
                    malformed = True
                continue
            if command.startswith("$(", index):
                end, script = _scan_command_substitution(command, index)
                expandable = True
                if end is None:
                    malformed = True
                    value.append(command[index:])
                    index = len(command)
                    break
                value.append(command[index:end])
                nested.append(script or "")
                index = end
                continue
            if char == "`":
                end, script = _scan_backticks(command, index)
                expandable = True
                if end is None:
                    malformed = True
                    value.append(command[index:])
                    index = len(command)
                    break
                value.append(command[index:end])
                nested.append(script or "")
                index = end
                continue
            if char == "$":
                expandable = True
            value.append(char)
            index += 1
        raw = command[start:index]
        token_value = "".join(value)
        # A wholly single-quoted leading `$`/`~` is literal filename text, not
        # a parameter/tilde expansion. Prefixing `./` is lexically equivalent
        # for that relative path and prevents downstream symbolic-root matching.
        if (
            len(raw) >= 2
            and raw.startswith("'")
            and raw.endswith("'")
            and token_value.startswith(("$", "~"))
        ):
            token_value = f"./{token_value}"
        tokens.append(_Token("word", token_value, raw, expandable))

    return _Lexed(tuple(tokens), tuple(nested), malformed)


def _units(tokens: tuple[_Token, ...]) -> Iterator[_Unit]:
    current: list[_Token] = []
    before: str | None = None
    for token in tokens:
        if token.kind == "op" and token.value in _CONTROL_OPERATORS:
            if current:
                yield _Unit(tuple(current), before, token.value)
                current = []
            before = token.value
            continue
        current.append(token)
    if current:
        yield _Unit(tuple(current), before, None)


def _assignment(token: _Token) -> tuple[str, ShellWord] | None:
    if token.kind != "word":
        return None
    match = _ASSIGNMENT_RE.fullmatch(token.value)
    if not match:
        return None
    name = token.value.split("=", 1)[0]
    raw_value = token.raw.split("=", 1)[1] if "=" in token.raw else match.group(1)
    value = match.group(1)
    if (
        len(raw_value) >= 2
        and raw_value.startswith("'")
        and raw_value.endswith("'")
        and value.startswith(("$", "~"))
    ):
        value = f"./{value}"
    return name, ShellWord(value, raw_value, token.expandable)


def _command_and_args(words: list[ShellWord]) -> tuple[str | None, list[ShellWord], dict[str, ShellWord]]:
    local: dict[str, ShellWord] = {}
    index = 0
    while index < len(words):
        fake = _Token("word", words[index].value, words[index].raw, words[index].expandable)
        assignment = _assignment(fake)
        if not assignment:
            break
        local[assignment[0]] = assignment[1]
        index += 1

    while index < len(words):
        command = words[index].value.rsplit("/", 1)[-1].lower()
        if command in _WRAPPERS:
            index += 1
            continue
        if command in {"sudo", "env"}:
            index += 1
            while index < len(words):
                value = words[index].value
                assignment = _assignment(_Token("word", value, words[index].raw, words[index].expandable))
                if assignment:
                    local[assignment[0]] = assignment[1]
                    index += 1
                    continue
                if value.startswith("-"):
                    index += 1
                    if value in {"-u", "-g", "-h", "-p", "-C", "--user", "--group", "--host", "--prompt", "--chdir"} and index < len(words):
                        index += 1
                    continue
                break
            continue
        return command, words[index + 1:], local
    return None, [], local


def _resolve_word(word: ShellWord, assignments: dict[str, ShellWord]) -> ShellWord:
    if not word.expandable:
        return word
    value = word.value
    expandable = word.expandable
    for _ in range(4):
        changed = False
        unresolved = False

        def replace(match: re.Match[str]) -> str:
            nonlocal changed, unresolved
            name = match.group(1) or match.group(2)
            if name in {"HOME", "HERMES_HOME"}:
                return match.group(0)
            assigned = assignments.get(name)
            if assigned is None or assigned.expandable:
                unresolved = True
                return match.group(0)
            changed = True
            return assigned.value

        replaced = _PARAMETER_RE.sub(replace, value)
        value = replaced
        if unresolved:
            return ShellWord(value, word.raw, True)
        if not changed:
            break
        expandable = False
    if re.search(r"\$\(|`|\$\(\(|\$\[", value):
        expandable = True
    if expandable and not re.search(r"\$(?:\{)?(?:HOME|HERMES_HOME)(?:\})?(?:/|$)", value):
        return ShellWord(value, word.raw, True)
    return ShellWord(value, word.raw, False)


def _redirections(tokens: tuple[_Token, ...]) -> tuple[list[tuple[str, ShellWord]], list[ShellWord], bool]:
    sinks: list[tuple[str, ShellWord]] = []
    words: list[ShellWord] = []
    malformed = False
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token.kind == "word" and token.value.isdigit() and index + 1 < len(tokens):
            following = tokens[index + 1]
            if following.kind == "op" and following.value in _REDIRECTION_OPERATORS:
                index += 1
                token = following
        if token.kind == "op" and token.value in _REDIRECTION_OPERATORS:
            operator = token.value
            index += 1
            if index >= len(tokens) or tokens[index].kind != "word":
                if operator in _OUTPUT_REDIRECTIONS:
                    malformed = True
                continue
            target = tokens[index]
            if operator in _OUTPUT_REDIRECTIONS:
                sinks.append((operator, ShellWord(target.value, target.raw, target.expandable)))
            # >& and <& duplicate/close descriptors; <, <<, <<< are reads.
            index += 1
            continue
        if token.kind == "word":
            words.append(ShellWord(token.value, token.raw, token.expandable))
        index += 1
    return sinks, words, malformed


def _tee_targets(args: list[ShellWord]) -> list[ShellWord]:
    targets: list[ShellWord] = []
    options = True
    for arg in args:
        value = arg.value
        if options and value == "--":
            options = False
            continue
        if options and value.startswith("-") and value != "-":
            continue
        if value != "-":
            targets.append(arg)
    return targets


def _copy_targets(command: str, args: list[ShellWord]) -> list[ShellWord]:
    operands: list[ShellWord] = []
    target_directory: ShellWord | None = None
    options = True
    index = 0
    options_with_arg = {
        "cp": {"-S", "--suffix", "--backup", "--reflink", "--sparse", "--context"},
        "mv": {"-S", "--suffix", "--backup", "--context"},
        "install": {"-m", "--mode", "-o", "--owner", "-g", "--group", "-S", "--suffix", "--context"},
    }[command]
    directory_mode = False
    while index < len(args):
        arg = args[index]
        value = arg.value
        if options and value == "--":
            options = False
            index += 1
            continue
        if options and value in {"-t", "--target-directory"}:
            if index + 1 < len(args):
                target_directory = args[index + 1]
                index += 2
                continue
            return [ShellWord("", value, True)]
        if options and value.startswith("--target-directory="):
            target_directory = ShellWord(value.split("=", 1)[1], arg.raw, arg.expandable)
            index += 1
            continue
        if command == "install" and options and value in {"-d", "--directory"}:
            directory_mode = True
            index += 1
            continue
        if options and value in options_with_arg:
            index += 2
            continue
        if options and value.startswith("-") and value != "-":
            index += 1
            continue
        operands.append(arg)
        index += 1
    if target_directory is not None:
        return [target_directory]
    if directory_mode:
        return operands
    return operands[-1:] if len(operands) >= 2 else []


def _in_place_targets(command: str, args: list[ShellWord]) -> list[ShellWord]:
    inplace = False
    program_owned = False
    operands: list[ShellWord] = []
    non_options: list[ShellWord] = []
    index = 0
    while index < len(args):
        arg = args[index]
        value = arg.value
        if value == "--":
            operands.extend(args[index + 1:])
            break
        if value.startswith("--in-place"):
            inplace = True
            index += 1
            continue
        if value.startswith("-") and value != "-":
            short = value[1:]
            if "i" in short:
                inplace = True
            if command == "sed":
                if value in {"-e", "--expression", "-f", "--file"}:
                    index += 2
                    program_owned = True
                    continue
                if short.startswith(("e", "f")) and len(short) > 1:
                    program_owned = True
            elif "e" in short:
                # perl/ruby -e, including bundles such as -pe, own the next word.
                if short.endswith("e"):
                    index += 2
                else:
                    index += 1
                program_owned = True
                continue
            index += 1
            continue
        non_options.append(arg)
        if not program_owned:
            program_owned = True
        else:
            operands.append(arg)
        index += 1
    # `sed -i FILE` is malformed as sed syntax but still attempts an in-place
    # mutation using FILE as the program with no input file.  Keep the operand
    # conservative: it may be the intended write target under obfuscated input.
    if inplace and command == "sed" and not operands and len(non_options) == 1:
        return non_options
    return operands if inplace else []


def _sink(operation: str, word: ShellWord, assignments: dict[str, ShellWord]) -> ShellWriteSink:
    resolved = _resolve_word(word, assignments)
    return ShellWriteSink(operation, resolved.value, resolved.expandable, False)


def iter_shell_write_sinks(command: str) -> Iterator[ShellWriteSink]:
    """Yield command-owned file write destinations without executing *command*.

    One sink per destination, in script order, each attributed to the simple
    command (or compound-command redirection) that owns it.  Reads and fd
    duplications yield nothing.  Sinks whose destination the lexer cannot
    prove are yielded with ``expandable=True``; unparseable write syntax is
    yielded with ``ambiguous=True``.  Callers must treat both as fail-closed
    (see ``tools.approval._detect_sensitive_write_effect``).
    """
    lexed = _lex(command)
    assignments: dict[str, ShellWord] = {}
    saw_writer = False

    for unit in _units(lexed.tokens):
        redirections, words, malformed_redirection = _redirections(unit.tokens)
        for _, target in redirections:
            saw_writer = True
            yield _sink("redirection", target, assignments)
        if malformed_redirection:
            saw_writer = True
            yield ShellWriteSink("redirection", None, ambiguous=True)
        if not words:
            continue

        standalone_assignments: dict[str, ShellWord] = {}
        all_assignments = True
        for word in words:
            assignment = _assignment(_Token("word", word.value, word.raw, word.expandable))
            if assignment:
                standalone_assignments[assignment[0]] = assignment[1]
            else:
                all_assignments = False
                break
        if all_assignments:
            if unit.before in {None, ";", "\n", "{", "}"} and unit.after in {None, ";", "\n", "}"}:
                assignments.update(standalone_assignments)
            else:
                for name in standalone_assignments:
                    assignments.pop(name, None)
            continue

        command_name, args, local = _command_and_args(words)
        scope = {**assignments, **local}
        targets: list[ShellWord] = []
        operation = ""
        if command_name == "tee":
            operation = "tee"
            targets = _tee_targets(args)
            saw_writer = True
        elif command_name in {"cp", "mv", "install"}:
            operation = "copy"
            targets = _copy_targets(command_name, args)
            saw_writer = bool(targets)
        elif command_name in {"sed", "perl", "ruby"}:
            if command_name in {"perl", "ruby"}:
                operation = "in-place-perl-ruby"
            elif any(arg.value.startswith("--in-place") for arg in args):
                operation = "in-place-sed-long"
            else:
                operation = "in-place-sed"
            targets = _in_place_targets(command_name, args)
            saw_writer = saw_writer or bool(targets)
        for target in targets:
            yield _sink(operation, target, scope)

    for nested in lexed.nested_scripts:
        yield from iter_shell_write_sinks(nested)
    if lexed.malformed and saw_writer:
        yield ShellWriteSink("shell", None, ambiguous=True)
