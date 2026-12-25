# Contract v1.0 between renewal-agent-n8n and vllm-serving-lab

Two JSONL files carry synthetic dialogues from the first project to the second.

- `requests.v1.jsonl`: one line per model request, as the workflow really sent it (`requests.schema.json`).
- `expected.v1.jsonl`: one line per dialogue turn, what a correct outcome is (`expected.schema.json`). For scoring only: it never reaches the agent, the model or the load generator.

Each project keeps a byte-for-byte copy of this folder as `contract/` and a test that compares it with `SHA256SUMS`.
Extra fields are allowed; a required field or an enum changes only as a new version of this folder.
All names, prices and companies in the samples are invented.
