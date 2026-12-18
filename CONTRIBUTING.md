# Contributing to DeskDive

DeskDive is built around a small core (~17 MB single native binary) and fast iteration. Because the primary maintainer's workstation runs Linux X11, community contributions across macOS, Windows, Wayland compositors, and local model setups are essential. See [`GOVERNANCE.md`](GOVERNANCE.md) for priority platform areas and the path to becoming a Triage Collaborator or Platform Maintainer.

DeskDive follows an **open intake, strict merge bar** workflow: opening a PR is lightweight, while safety, licensing, binary-size, and verification standards before merge remain strict.

## Before opening a pull request

### Direct PRs welcome

You do not need prior issue approval before opening a PR for:

- Bug fixes with clear reproduction steps and verification
- macOS, Windows, or Linux Wayland (Hyprland, KDE Plasma, GNOME) platform fixes and backend support
- Model adapters, routing improvements, and tests
- Accurate documentation updates and typo fixes

### Discuss first (recommended for major changes)

For changes that modify core traits ([`DesktopBackend`](src/desktop/mod.rs), [`Overlay`](src/overlay/mod.rs), [`AudioBackend`](src/audio/mod.rs), [`Brain` / `Motor` / `Verify`](src/models/mod.rs)), add dependencies that meaningfully grow the ~17 MB release binary, touch safety gates (physical takeover or `Confirm`), or introduce a large new feature, open a short Issue or [Discussion](https://github.com/lymvista/DeskDive/discussions) first so we can align on scope and avoid rework.

### Out-of-scope PRs

Unsolicited badge-only edits, drive-by repo-wide formatting sweeps, speculative refactors, or untested PRs may be closed without review.

### Questions and setup help

Use [GitHub Discussions](https://github.com/lymvista/DeskDive/discussions) for installation questions, routing configs, and local model setups instead of opening an issue.

Community expectations are in the [Code of Conduct](CODE_OF_CONDUCT.md).

## AI-assisted contributions

**AI-assisted and AI-written code is welcome.** DeskDive evaluates contributions by correctness, scope, and verification, not by which editor or model helped write the patch.

Every PR using AI tools must meet the same standards:

1. Keep the change focused on a single concern (and discuss core trait, safety-gate, or major dependency changes early).
2. Actually test the modified behavior (automated checks plus real hardware or concrete reproduction where applicable).
3. Briefly note the tool/model used and what was tested in the PR template (checking whether a human also read the diff line by line is optional, and simply helps reviewers know where to focus).

Untested PRs (whether written by a human or AI), or diffs padded with unrelated defensive refactors, may be closed without review.

## Review cadence and community testing

- DeskDive reviews and merges PRs on a regular cadence aligned with the active release milestone, prioritizing focused bug fixes and real-hardware platform fixes.
- Real-machine testing on open PRs (especially macOS, Wayland compositors, and multi-monitor Windows) is welcome in PR comments and directly helps unblock merges.
- PRs with missing verification, failing CI, or merge conflicts may be labeled `needs-info` until updated (auto-closed after **30 days** of inactivity, and always reopenable).
- Valid work targeting an upcoming milestone may be labeled `deferred` while the current milestone settles.

## Architecture

- Implement desktop, HUD, and audio changes behind [`DesktopBackend`](src/desktop/mod.rs),
  [`Overlay`](src/overlay/mod.rs), and [`AudioBackend`](src/audio/mod.rs).
  Keep model adapters behind [`Brain`, `Motor`, and `Verify`](src/models/mod.rs).
- Keep platform code in target-specific modules. Gate Wayland and compositor
  support behind `--features wayland`. Report unsupported capabilities in
  `Capabilities` and `deskdive doctor`.
- Keep the default release build near 17 MB as a single binary. Record the
  release-size impact of new dependencies in the PR.

## Safety and protocols

- Physical mouse or keyboard input must let the user take over immediately.
  HUD `Stop` and double-Escape must release held inputs. Leave `input_injection`
  unavailable on backends that cannot demonstrate both guarantees.
- Destructive actions require a physical click on `Confirm` in the local HUD.
  MCP requests, model output, and synthetic input must never bypass this gate.
- Exclude the HUD from screenshots and restore it after capture, including on
  error or cancellation.
- `deskdive mcp` owns stdin and stdout. Write only newline-delimited JSON-RPC
  to stdout, send diagnostics to stderr, and never prompt on a TTY.
- External command backends are opt-in through validated local TOML. Pass
  arguments as argv arrays and forbid `sh -c` interpolation. Bound execution
  time, reap child processes, and use environment variable names for credentials.

## Verification

Use Rust 1.89 or newer. Run these checks for your platform before submitting:

```sh
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
sh -n scripts/install.sh
```

On Linux, use Xvfb for the tests and check the Wayland feature build as well:

```sh
cargo clippy --locked --all-targets --features wayland -- -D warnings
xvfb-run -a cargo test --locked
xvfb-run -a cargo test --locked --features wayland
```

Report the OS, hardware or compositor, and observed before/after results for real desktop testing. Include exact commands and results for automated tests, builds, and lints, and state clearly what remains unverified. Never commit API keys, model weights, virtual environments, or private screen recordings.

## Licensing

Contributions are licensed under `MIT OR Apache-2.0`. Keep direct and transitive
dependencies compatible with both licenses and exclude GPL and AGPL dependencies.
The core binary must run without Python or Node.js.
