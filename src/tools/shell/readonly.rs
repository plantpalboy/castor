//! Conservative classifier for provably read-only `bash` commands.
//!
//! A command qualifies for the concurrent Phase-1 read lane only when every
//! pipe segment resolves to an explicit read-only allowlist program, the
//! command line contains no redirection, chaining, substitution, globbing,
//! or quoting constructs, and no flags outside the per-program allowlists
//! appear. Anything the classifier is not certain about stays on the
//! serialized Phase-3 barrier.

use super::scanner;

/// Programs whose every invocation is a pure read.
const UNCONDITIONAL: &[&str] = &[
    "ls", "cat", "head", "tail", "wc", "pwd", "echo", "rg", "grep",
];

/// Read-only subcommands (and, for multi-word tools, the read-only actions
/// beneath them). The parent program may also accept mutating subcommands,
/// so only these spellings qualify.
const SUBCOMMANDS: &[(&str, &[&str], &[&str])] = &[
    ("gh", &["pr", "issue"], &["view", "list", "show"]),
    ("cargo", &["tree", "metadata"], &[]),
];

/// Flags accepted per program (exact match, before `=` splitting). Every
/// other flag on an allowlisted program disqualifies the command: an
/// unlisted flag's semantics are unknown, and unknown means serialized.
const FLAGS: &[(&str, &[&str])] = &[
    (
        "ls",
        &[
            "-a",
            "-l",
            "-A",
            "-R",
            "-r",
            "-S",
            "-t",
            "-h",
            "--all",
            "--human-readable",
            "--recursive",
            "--almost-all",
            "--ignore-backups",
        ],
    ),
    (
        "head",
        &[
            "-n",
            "-c",
            "-q",
            "--lines",
            "--bytes",
            "--quiet",
            "--verbose",
        ],
    ),
    (
        "tail",
        &[
            "-n",
            "-c",
            "-q",
            "--lines",
            "--bytes",
            "--quiet",
            "--verbose",
        ],
    ),
    (
        "wc",
        &[
            "-l", "-c", "-w", "-m", "--lines", "--bytes", "--words", "--chars",
        ],
    ),
    (
        "rg",
        &[
            "-n",
            "-F",
            "-w",
            "-v",
            "-e",
            "-A",
            "-B",
            "-C",
            "--line-number",
            "--fixed-strings",
            "--word-regexp",
            "--invert-match",
            "--regexp",
            "--after-context",
            "--before-context",
            "--context",
        ],
    ),
    (
        "grep",
        &[
            "-n",
            "-r",
            "-R",
            "-F",
            "-w",
            "-v",
            "-c",
            "-l",
            "-e",
            "-A",
            "-B",
            "-C",
            "--line-number",
            "--recursive",
            "--fixed-strings",
            "--word-regexp",
            "--invert-match",
            "--count",
            "--files-with-matches",
            "--regexp",
            "--after-context",
            "--before-context",
            "--context",
        ],
    ),
    (
        "gh",
        &[
            "--repo", "--limit", "--json", "--state", "--author", "--base", "--head",
        ],
    ),
    (
        "cargo",
        &[
            "--quiet",
            "--offline",
            "--manifest-path",
            "--all-features",
            "--no-default-features",
            "--no-deps",
        ],
    ),
];

fn flag_allowlist(program: &str) -> Option<&'static [&'static str]> {
    FLAGS
        .iter()
        .find(|(name, _)| *name == program)
        .map(|(_, flags)| *flags)
}

fn subcommand_allowlist(
    program: &str,
) -> Option<(&'static [&'static str], &'static [&'static str])> {
    SUBCOMMANDS
        .iter()
        .find(|(name, _, _)| *name == program)
        .map(|(_, subs, actions)| (*subs, *actions))
}

/// Strip the path (and `.exe`) from a program token, matching how the
/// scanner resolves command names.
fn program_name(token: &str) -> String {
    scanner::command_name(token)
}

/// Flags that turn a read-only `git` subcommand into a mutating or
/// arbitrary-code-execution invocation (`git log --output=/etc/passwd`,
/// `git diff --ext-diff`): never qualify for the read lane.
const GIT_DISQUALIFYING_FLAGS: &[&str] = &["--output", "--ext-diff"];

fn git_flag_disqualifies(tok: &str) -> bool {
    let name = tok.split('=').next().unwrap_or(tok);
    GIT_DISQUALIFYING_FLAGS.contains(&name)
}

/// The first positional (non-flag, non-flag-value) tokens of a segment, so
/// subcommand allowlists can be checked without tripping on arguments.
fn positional_tokens(tokens: &[String]) -> Vec<&str> {
    let mut out = Vec::new();
    let mut expect_value = false;
    for tok in tokens {
        if expect_value {
            expect_value = false;
            continue;
        }
        if tok.starts_with('-') {
            // `-n 5` style flags consume the next token; `--flag=value`
            // and single-dash short clusters do not.
            let takes_value = matches!(
                tok.as_str(),
                "-n" | "-c"
                    | "-A"
                    | "-B"
                    | "-C"
                    | "-e"
                    | "--manifest-path"
                    | "--repo"
                    | "--limit"
                    | "--lines"
                    | "--bytes"
                    | "--after-context"
                    | "--before-context"
                    | "--context"
                    | "--regexp"
            );
            expect_value = takes_value && !tok.contains('=');
            continue;
        }
        out.push(tok.as_str());
    }
    out
}

fn segment_is_read_only(segment: &str) -> bool {
    let tokens: Vec<String> = segment.split_whitespace().map(str::to_string).collect();
    if tokens.is_empty() {
        return false;
    }
    let program = program_name(&tokens[0]);

    if program == "git" {
        // `git` itself spans read and write subcommands; only an explicit
        // read-only subcommand (the first positional token) qualifies, and
        // output-writing / external-diff flags disqualify the segment.
        let rest = &tokens[1..];
        if rest.iter().any(|t| git_flag_disqualifies(t)) {
            return false;
        }
        let sub = positional_tokens(rest)
            .first()
            .map(|s| s.to_ascii_lowercase());
        return matches!(
            sub.as_deref(),
            Some("status" | "log" | "diff" | "show" | "rev-parse")
        );
    }

    if let Some((subs, actions)) = subcommand_allowlist(&program) {
        // Only the subcommand and the action tokens are positionally
        // meaningful; trailing operands (issue numbers, paths) are inert.
        // Flags, however, must be allowlisted for the program: an unlisted
        // flag (e.g. `gh … --web`) disqualifies the segment.
        let allowed_flags = flag_allowlist(&program).unwrap_or(&[]);
        let mut expect_value = false;
        for tok in &tokens[1..] {
            if expect_value {
                expect_value = false;
                continue;
            }
            if !tok.starts_with('-') {
                continue;
            }
            let name = tok.split('=').next().unwrap_or(tok);
            if !allowed_flags.contains(&name) {
                return false;
            }
            expect_value = matches!(
                name,
                "--repo"
                    | "--limit"
                    | "--manifest-path"
                    | "--after-context"
                    | "--before-context"
                    | "--context"
                    | "--regexp"
            );
        }
        // Plain operands (issue numbers, paths, `--no-deps`-style longs
        // already checked above) are inert for the subcommand decision.
        let positionals = positional_tokens(&tokens[1..]);
        return match positionals.first() {
            Some(sub) => {
                let sub = sub.to_ascii_lowercase();
                if !subs.contains(&sub.as_str()) {
                    return false;
                }
                match (positionals.get(1), actions.is_empty()) {
                    // Single-word subcommands (`cargo tree`) carry no action.
                    (_, true) => true,
                    // `gh pr view` / `gh issue list`: the action must be
                    // allowlisted; `gh pr merge` fails here.
                    (Some(action), false) => {
                        actions.contains(&action.to_ascii_lowercase().as_str())
                    }
                    (None, false) => false,
                }
            }
            None => false,
        };
    }

    if !UNCONDITIONAL.contains(&program.as_str()) {
        return false;
    }
    let allowed_flags: &[&str] = flag_allowlist(&program).unwrap_or(&[]);

    // Unconditionally read-only programs: flags must be allowlisted; plain
    // operands (paths, patterns) are accepted — the command-level scan
    // already rejected metacharacters, so operands here are inert tokens.
    // The POSIX legacy bare-number forms (`tail -20`, `head -5`) are
    // accepted as numeric operands of the count flags.
    let mut expect_value = false;
    for tok in &tokens[1..] {
        if expect_value {
            expect_value = false;
            continue;
        }
        if tok.starts_with('-') {
            let name = tok.split('=').next().unwrap_or(tok);
            if !allowed_flags.contains(&name) {
                // Legacy `head -N` / `tail -N`: the digits are the count.
                let digits = &name[1..];
                if !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit()) {
                    continue;
                }
                return false;
            }
            expect_value = matches!(name, "-n" | "-c" | "-A" | "-B" | "-C" | "-e");
        }
    }
    true
}

/// Pure decision: may this `bash` command run in the concurrent Phase-1
/// read lane instead of the serialized Phase-3 barrier?
///
/// The command qualifies only when, verbatim:
/// - it contains no quoting / expansion / redirection / chaining / globbing
///   characters (the scan is deliberately character-exact: `(`, `)`, `$`,
///   backtick, `>`, `<`, `;`, `&`, `|` chains, `*`, `?`, `[`, `]`, `{`, `}`,
///   `!`, quotes, `~`, `#`, and control whitespace all disqualify),
/// - splitting on `|` yields one or more segments, each starting with an
///   allowlisted read-only program (`git status/log/diff/show/rev-parse`,
///   `rg`, `grep`, `ls`, `cat`, `head`, `tail`, `wc`, `pwd`, `echo`,
///   `gh pr/issue`, `cargo tree/metadata`),
/// - every flag on an allowlisted program is itself allowlisted.
///
/// `run_in_background` is the caller's responsibility to exclude (a background
/// spawn never reaches this lane); this function classifies the command text.
pub fn is_read_only_bash_command(command: &str) -> bool {
    let cmd = command.trim();
    if cmd.is_empty() {
        return false;
    }
    if cmd.chars().any(|c| {
        matches!(
            c,
            '$' | '`'
                | '>'
                | '<'
                | ';'
                | '&'
                | '*'
                | '?'
                | '['
                | ']'
                | '{'
                | '}'
                | '!'
                | '('
                | ')'
                | '\''
                | '"'
                | '~'
                | '#'
                | '\n'
                | '\r'
                | '\t'
        )
    }) {
        return false;
    }
    cmd.split('|').all(segment_is_read_only)
}

#[cfg(test)]
mod tests {
    use super::is_read_only_bash_command as ok;

    #[test]
    fn allowlisted_commands_qualify() {
        for cmd in [
            "git status",
            "git log --oneline -20",
            "git diff HEAD",
            "git show HEAD:src/main.rs",
            "git rev-parse HEAD",
            "rg -n TODO src",
            "grep -r pattern .",
            "ls -l -a",
            "cat src/main.rs",
            "head -n 50 Cargo.toml",
            "tail -20 out.log",
            "wc -l src/lib.rs",
            "pwd",
            "echo hello",
            "gh pr view 42",
            "gh issue list --limit 20",
            "cargo tree",
            "cargo metadata --no-deps",
            // Pipelines of allowlisted segments.
            "git log --oneline | head -5",
            "rg -n foo src | wc -l",
        ] {
            assert!(ok(cmd), "must qualify: {cmd}");
        }
    }

    #[test]
    fn redirections_and_chaining_are_rejected() {
        for cmd in [
            "echo hi > out.txt",
            "echo hi >> out.txt",
            "cat a | tee b",
            "ls; pwd",
            "ls && pwd",
            "ls || pwd",
            "echo $(whoami)",
            "echo `whoami`",
            "(ls)",
            "ls > /dev/null",
            "cat < input",
        ] {
            assert!(!ok(cmd), "must be rejected: {cmd}");
        }
    }

    #[test]
    fn non_allowlisted_and_mutating_programs_are_rejected() {
        for cmd in [
            "rm -rf target",
            "cargo build",
            "cargo test",
            "git commit -m x",
            "git push",
            "gh pr merge 1",
            "gh repo delete x",
            "sudo ls",
            "python -c print(1)",
            "npm install",
        ] {
            assert!(!ok(cmd), "must be rejected: {cmd}");
        }
    }

    #[test]
    fn unknown_flags_and_globs_are_rejected() {
        for cmd in [
            "ls --delete",
            "rg --pre x",
            "grep -P pattern",
            "cat *.rs",
            "ls ?.txt",
            "head -n50 file",
            "ls ~",
            "echo $HOME",
            "echo {a..b}",
            "git status > out.txt",
            // Output-writing / external-diff flags turn a read-only git
            // subcommand into a write or arbitrary-code-execution path.
            "git log --output=/etc/passwd",
            "git diff --ext-diff",
            "git show --output=x",
            // `--web` is no longer an allowlisted gh flag.
            "gh pr view --web",
        ] {
            assert!(!ok(cmd), "must be rejected: {cmd}");
        }
    }

    #[test]
    fn empty_and_interactive_commands_are_rejected() {
        assert!(!ok(""));
        assert!(!ok("   "));
        // `-i` is not on any allowlist: an interactive or case-insensitive
        // unknown-mode flag disqualifies the segment.
        assert!(!ok("grep -i pattern file"));
        assert!(!ok("rg -i foo"));
    }
}
