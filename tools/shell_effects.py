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
``cp``/``sed`` source operand, and for ``<``, ``<<``, ``<<<`` (input
operations), plus ``>&``/``<&`` when they duplicate a descriptor.

Sinks are collected per command, and only for commands whose write destination
is recoverable from arguments alone: ``tee`` (every non-option operand),
``cp``/``mv``/``install`` (the final operand or ``-t``/``--target-directory``,
plus every operand for ``install -d``), and ``sed``/``perl``/``ruby`` in
in-place mode (``-i``/``--in-place`` targets, skipping the program operand).
Output redirections (``>``, ``>>``, ``>|``, ``&>``, ``&>>``, ``<>``, including
``2>``-style fd prefixes) are sinks for whichever command owns them.  ``>&``
is a sink when its target is a file rather than a descriptor (Bash semantics:
``printf x >& /etc/hosts`` overwrites the file; ``2>&1`` and ``>&-`` do not).

Wrappers are unwrapped and their assignments joined into the same scope:
``command``, ``exec``, ``nohup``, ``setsid``, ``time``, ``nice``, ``timeout``,
``stdbuf``, ``sudo``, ``env``.  Each consumes its own options (``sudo -u
root``, ``nice -n 5``, ``stdbuf -o0``, ``timeout 5`` — the duration is not the
command), and ``sudo``/``env`` also consume assignments.  ``command -v``/``-V``
only look a name up and yield nothing.

Wrappers whose argument *is* a command are re-lexed recursively so the write
behind them keeps its own sink: ``eval``, ``xargs``, ``find -exec``/``-execdir``/
``-ok``/``-okdir`` (up to the ``;`` or ``+`` terminator), and ``env -S``.  A
payload nested more than four wrappers deep is reported as an unresolved sink
rather than dropped.  `find`'s ``{}`` placeholder is the path `find` matched,
which the lexer cannot see — a command that *writes* to it (``tee {}``,
``cp /tmp/key {}``, ``sed -i 's/a/b/' {}``, ``{}.bak``) is therefore re-labelled
as an unresolved destination and fails closed, while a read-only ``-exec cat {}``
has no sink at all.  There is deliberately no exemption for a scratch search
root: ``find /tmp -name x`` can match a symlink to ``/etc/sudoers``, and
``tee``/``sed -i`` follow it.  Reserved words in command position (``do``, ``then``,
``else``, ``elif``, ``!``, ``if``, ``for``, ``while``, ``until``, ``case``,
``select``, ``function``, ``done``, ``fi``, ``esac``) are dropped from the unit
they introduce or close, so ``for f in a; do tee ~/.bashrc; done`` and
``if true; then tee ~/.bashrc; fi`` keep their sink in both the compact and the
newline spelling.

Known limits (deliberate, documented rather than guessed):

- A parameter is resolved only from a literal same-scope assignment
  (``DEST=/tmp/x; tee "$DEST"``) and only within the units that share that
  assignment's scope; ``$HOME``/``$HERMES_HOME`` are kept symbolic so the
  downstream path matcher can still recognise them.  Anything else — command
  substitution, backticks, ``${...}`` forms the resolver cannot prove, or a
  variable assigned in an outer/parallel scope — is yielded with
  ``expandable=True``, and the caller fails closed.
- An interpreter script (``python -c "open(...).write"``) produces no sink
  here; ``bash -c``/``sh -c`` payloads and interpreter ``-e``/``-c`` scripts
  are gated by the separate shell-``-c``/heredoc and interpreter rules in
  ``tools.approval``.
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
# Reserved words that can only appear in command position.  They are not
# separators in the operator sense, but a word in command position that is one
# of these starts a new unit: `for f in a; do tee ~/.bashrc; done` puts `do` in
# front of the real command, and without this the unit's command word would be
# `do` and the write would be lost.  `while`/`until`/`if`/`case`/`select`/
# `function` lead a compound command, `do`/`then`/`else`/`elif`/`!` precede its
# body, and `done`/`fi`/`esac` close it.
_COMMAND_POSITION_KEYWORDS = {
    "do",
    "then",
    "else",
    "elif",
    "while",
    "until",
    "!",
    "if",
    "for",
    "case",
    "select",
    "function",
    "done",
    "fi",
    "esac",
}
# Wrapper words: the word is skipped and the wrapped command is unwrapped.
# `nice`/`timeout`/`stdbuf` DO execute their argument, so they belong here.
_WRAPPERS = {
    "command",
    "exec",
    "nohup",
    "setsid",
    "time",
    "nice",
    "timeout",
    "stdbuf",
    "sudo",
    "env",
}
# Options that consume the following word, per wrapper.  Everything else that
# starts with `-` is skipped on its own (`--opt=value` needs no extra word).
_WRAPPER_OPTION_ARGS = {
    "sudo": {"-u", "-g", "-h", "-p", "-C", "--user", "--group", "--host", "--prompt", "--chdir"},
    "env": {"-u", "--unset", "-C", "--chdir", "-S", "--split-string"},
    "exec": {"-a"},
    "time": {"-f", "-o"},
    "nice": {"-n", "--adjustment"},
    "timeout": {"-s", "--signal", "-k", "--kill-after"},
    "stdbuf": {"-i", "-o", "-e", "--input", "--output", "--error"},
    # Only flags that take a *separate* word belong here.  GNU xargs accepts
    # several arguments only in attached form (`-i{}`, `-l2`, `--replace=STR`),
    # so the bare spelling does NOT consume the next word: `xargs -i tee f`
    # runs `tee`, it does not treat `tee` as the replacement string.
    "xargs": {
        "-I", "-L", "-n", "-P", "-s", "-d", "-E", "-a",
        "--max-args", "--max-procs", "--max-chars",
        "--delimiter", "--arg-file", "--process-slot-var",
    },
}
# Leading positional words a wrapper consumes before the real command:
# `timeout 5 tee …` — `5` is the duration, `tee` is the command.
_WRAPPER_LEADING_POSITIONALS = {"timeout": 1}
# `command -v`/`-V` look a name up instead of executing it.
_WRAPPER_LOOKUP_ONLY_OPTIONS = {"command": {"-v", "-V"}}
# `find -exec <cmd> … \;` runs <cmd> with a path substituted for `{}`.  The
# nested command is re-lexed from its raw words, so a write behind -exec keeps
# its own sink.  Terminators: `;` (as a word) or `+`.
_FIND_EXEC_PRIMARIES = {"-exec", "-execdir", "-ok", "-okdir"}
# `find` substitutes the matched path for `{}` before running its `-exec`
# command, so the placeholder stands for a path the lexer cannot see (the
# search root and its predicates do not prove what was matched — a match under
# /tmp can still be a symlink to /etc/sudoers).  Rewrite the placeholder to a
# parameter the resolver cannot prove so the ordinary
# ``expandable=True`` / ``unresolved write destination`` fail-closed path
# handles it, without inventing a new sink kind.
_FIND_PLACEHOLDER = "{}"
_FIND_PLACEHOLDER_UNKNOWN = "$__FIND_EXEC_MATCH__"
_MAX_SHELL_EFFECT_DEPTH = 4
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
    # `{}` is find's substitution placeholder.  Bash only treats a bare `{`/`}`
    # as a brace-group reserved word in command position; as an *argument* the
    # two characters arrive literally (`find -exec tee {} +` passes `{}` to
    # find).  Lexing it as the `{`+`}` operator pair silently drops it from the
    # argument list, which is how a write to the matched path lost its sink.
    if command.startswith("{}", index):
        return None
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
            # `find -exec cmd {} +` hands the literal two-character token `{}`
            # to the command; it is not the `{`+`}` brace-group operator pair.
            # Consume both characters as word text so the placeholder survives
            # into the argument list and can be attributed as a write target.
            if command.startswith("{}", index):
                value.append("{}")
                index += 2
                continue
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
        # A reserved word in command position introduces or closes a compound
        # command; it is not the command itself.  Drop it so the command it
        # guards (`do tee ~/.bashrc`) keeps its own write sink.
        if (
            not current
            and token.kind == "word"
            and token.value in _COMMAND_POSITION_KEYWORDS
        ):
            before = before or ";"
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
        if command not in _WRAPPERS:
            return command, words[index + 1:], local
        option_args = _WRAPPER_OPTION_ARGS.get(command, set())
        lookup_only = _WRAPPER_LOOKUP_ONLY_OPTIONS.get(command, set())
        leading = _WRAPPER_LEADING_POSITIONALS.get(command, 0)
        index += 1
        # Options and (for sudo/env) assignments belong to the wrapper.  An
        # option that only looks a name up (`command -v`) means the word after
        # it is that name, never a command to execute.
        while index < len(words):
            value = words[index].value
            assignment = _assignment(
                _Token("word", value, words[index].raw, words[index].expandable)
            )
            if assignment:
                local[assignment[0]] = assignment[1]
                index += 1
                continue
            if value.startswith("-") and value != "-":
                if value in lookup_only:
                    return None, [], local
                index += 1
                if value in option_args and index < len(words):
                    index += 1
                continue
            break
        # `timeout 5 tee …`: the duration is not the command.
        while leading > 0 and index < len(words):
            index += 1
            leading -= 1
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
            # `>&word` is a descriptor duplication only when word is a
            # descriptor number or `-`; Bash treats any other word as a
            # stdout+stderr *file* redirect, so `printf x >& /etc/hosts`
            # overwrites /etc/hosts.  `2>&1`, `exec 3>&1`, `>&-` stay dups.
            # `<&` is always a duplication (no file-redirect spelling).
            duplication = operator in {">&", "<&"} and (
                target.value == "-" or target.value.isdigit()
            )
            if operator in _OUTPUT_REDIRECTIONS or (
                operator == ">&" and not duplication
            ):
                sinks.append((operator, ShellWord(target.value, target.raw, target.expandable)))
            # <, <<, <<< are reads; >& / <& are duplications when the target
            # is a descriptor.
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


def _placeholder_targets(payload: str) -> str:
    """Rewrite find's ``{}`` placeholder in a re-lexed -exec payload.

    ``find`` substitutes the matched path for ``{}`` before exec'ing, and the
    lexer cannot see that path: the search root proves nothing (a match under
    ``/tmp`` can still be a symlink to ``/etc/sudoers``, and ``tee`` follows
    symlinks).  Rewrite the placeholder to a parameter the resolver cannot
    prove so the ordinary ``expandable=True`` path reports it as
    ``unresolved write destination`` and the caller fails closed.  A
    read-only ``-exec cat {}`` still yields no sink at all, so it stays
    allowed.
    """
    if _FIND_PLACEHOLDER not in payload:
        return payload
    return payload.replace(_FIND_PLACEHOLDER, _FIND_PLACEHOLDER_UNKNOWN)


def _nested_command_payloads(command_name: str | None, args: list[ShellWord]) -> list[str]:
    """Return commands a wrapper/primitive executes, as re-lexable script text.

    Only the wrappers whose argument *is* a command are covered here; the shell
    ``-c`` payload and interpreter ``-e``/``-c`` scripts are gated by their own
    rules in ``tools.approval`` and are not duplicated.
    """
    if not command_name:
        return []
    if command_name == "eval":
        payload = " ".join(arg.value for arg in args).strip()
        return [payload] if payload else []
    if command_name == "xargs":
        # The invoked command follows xargs' own options; a payload that starts
        # with an option (no command) is xargs' default `echo`, so skip it.
        index = 0
        option_args = _WRAPPER_OPTION_ARGS["xargs"]
        while index < len(args):
            value = args[index].value
            if value == "--":
                index += 1
                break
            if value.startswith("-") and value != "-":
                index += 1
                if value in option_args and index < len(args):
                    index += 1
                continue
            break
        payload = " ".join(arg.value for arg in args[index:]).strip()
        return [payload] if payload else []
    if command_name == "find":
        payloads: list[str] = []
        index = 0
        while index < len(args):
            if args[index].value not in _FIND_EXEC_PRIMARIES:
                index += 1
                continue
            index += 1
            inner: list[str] = []
            while index < len(args) and args[index].value not in {";", "+"}:
                inner.append(args[index].value)
                index += 1
            index += 1  # step past the terminator
            payload = " ".join(inner).strip()
            if payload:
                payloads.append(_placeholder_targets(payload))
        return payloads
    return []


def _split_string_payloads(words: list[ShellWord]) -> list[str]:
    """`env -S 'tee ~/.bashrc'` / `--split-string` executes the split string.

    ``env`` is unwrapped by ``_command_and_args``, which consumes ``-S`` *and*
    its argument as an option pair — correct for a plain command word, but it
    swallows the command when the option's argument is the script itself.
    Scan the raw words for the payload instead, before that unwrapping.

    The ``env`` word need not be first: any chain of wrappers in front of it
    (``sudo env -S …``, ``timeout 5 env -S '…'``, ``nice -n 5 env -S '…'``)
    reaches the same payload, so skip the wrappers' own words/options first.
    """
    if not words:
        return []
    index = 0
    # Walk the wrapper chain in front of `env`, consuming each wrapper's own
    # options (and `timeout`'s leading duration) exactly as execution would.
    while index < len(words):
        word = words[index].value.rsplit("/", 1)[-1].lower()
        if word == "env":
            break
        if word not in _WRAPPERS:
            return []
        option_args = _WRAPPER_OPTION_ARGS.get(word, set())
        leading = _WRAPPER_LEADING_POSITIONALS.get(word, 0)
        index += 1
        while index < len(words):
            value = words[index].value
            if value.startswith("-") and value != "-":
                index += 1
                if value in option_args and index < len(words):
                    index += 1
                continue
            break
        while leading > 0 and index < len(words):
            index += 1
            leading -= 1
    if index >= len(words):
        return []
    payloads: list[str] = []
    index += 1
    while index < len(words):
        value = words[index].value
        if value in {"-S", "--split-string"}:
            if index + 1 < len(words):
                payloads.append(words[index + 1].value)
            index += 2
            continue
        if value.startswith("--split-string="):
            payloads.append(value.split("=", 1)[1])
        index += 1
    return payloads


def _sink(operation: str, word: ShellWord, assignments: dict[str, ShellWord]) -> ShellWriteSink:
    resolved = _resolve_word(word, assignments)
    return ShellWriteSink(operation, resolved.value, resolved.expandable, False)


def iter_shell_write_sinks(command: str, *, _depth: int = 0) -> Iterator[ShellWriteSink]:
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

        # Wrappers whose argument is itself a command (`eval`, `xargs`, `find
        # -exec`, `env -S`): recurse on the payload so a write behind them
        # keeps its own sink instead of vanishing with the wrapper's word.
        payloads = _nested_command_payloads(command_name, args)
        payloads.extend(_split_string_payloads(words))
        if payloads and _depth >= _MAX_SHELL_EFFECT_DEPTH:
            # Deeper than we are willing to walk (`eval eval eval …`): report
            # an unresolved sink rather than dropping the payload, so the
            # caller still fails closed.
            saw_writer = True
            yield ShellWriteSink("shell", None, ambiguous=True)
        elif payloads:
            for payload in payloads:
                yield from iter_shell_write_sinks(payload, _depth=_depth + 1)

    for nested in lexed.nested_scripts:
        yield from iter_shell_write_sinks(nested, _depth=_depth)
    if lexed.malformed and saw_writer:
        yield ShellWriteSink("shell", None, ambiguous=True)
