# Contributing to `mri`

Contributions, bug reports, and test fixtures for new GGUF/Safetensors architectures are very welcome.

## Development Setup

Install [Blood](https://blood-lang.org) (pinned in [`.blood-version`](.blood-version)):

```sh
curl -fsSL https://blood-lang.org/install.sh | sh
export PATH="$HOME/.blood/bin:$PATH"
```

## Verification Gates

Every pull request must pass all four gates with zero errors and zero lint findings:

```sh
blood check .
blood lint .
blood test --engine native .
blood build --release -o ./mri
```

## Guidelines

- **Zero `unsafe`, zero C/FFI.** Keep `mri` 100% pure, memory-safe Blood.
- **Never read weight payloads into memory.** All file inspection must use bounded header reads via `std.sys.Fs.read_exact_at`.
- **Deterministic tests under `MemFs`.** Unit and CLI tests must run without touching the host filesystem by providing `std.sys.MemFs` and `std.sys.Stdio.Capture`.
- **Fuzz safety.** Any new binary parser branch should remain total under arbitrary byte input (verified by the `std.Tape` property test in `tests.blood`).
