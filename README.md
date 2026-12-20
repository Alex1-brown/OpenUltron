# OpenUltron

OpenUltron is an offline-first experimental desktop assistant built from small, inspectable Python components.

## Design

- **Language layer:** a tiny trainable classifier implemented with the Python standard library. It is not a large language model and does not have ChatGPT-level language ability.
- **Reasoning core:** intent routing, task decomposition, and deterministic tools.
- **Memory:** local SQLite database.
- **Skills:** declarative skill registry plus a guarded Python skill proposal workflow.
- **Self-development:** drafts are reviewed and tested before activation. No automatic modification of the core.

## Requirements

- Python 3.10+
- No third-party packages required for the initial version.
- Internet is not required to run the application.

## Run

```bash
python main.py
```

## Safety model

Generated code is untrusted. The initial skill workflow performs static checks and executes tests in a separate Python process with a timeout and isolated interpreter flags. This is defense-in-depth, **not a hardened security sandbox**. Do not approve or run code from unknown sources. OpenUltron asks before performing actions that modify files or execute a skill.

## Current scope

This is a practical prototype foundation, not a self-aware system or a general-purpose LLM. The small classifier can be trained locally from examples; its capabilities improve only within the data and algorithms provided.
