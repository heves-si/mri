# Contributing to MRI

Start with a checkpoint that works differently in MRI and an upstream reader. Include the MRI version, operating system, command, expected result and actual result. Link to a public model revision or upstream test when possible. Keep private checkpoints, paths and credentials out of reports.

## Build and test

```sh
curl -fsSL https://blood-lang.org/install.sh | sh -s -- --version "$(cat .blood-version)"
export PATH="$HOME/.blood/bin:$PATH"
make all
./mri demo
```

`make all` runs the type checker, linter, native tests and release build with Full LTO. Keep the linter at zero findings.

CI also compares MRI with Hugging Face Safetensors and llama.cpp. See [upstream checks](bench/README.md) to reproduce them or check your own files. For performance changes, include the exact command, tool versions, hardware and raw timings. Identify whether the command reads headers or weight data.

- Keep the production CLI in safe Blood without external runtime dependencies.
- Bound reads of untrusted headers. Only the audit should stream weight data.
- Use the existing MemFs and Stdio capture tests for CLI behavior. For format compatibility, prefer cases from the upstream projects.
