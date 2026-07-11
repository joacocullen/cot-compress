# DeepAgents Spike For PT Harness

DeepAgents is a strong general-purpose agent framework, but the PT experiment
needs the harness to be boring and transparent: same task, same seed, same tools,
and the only intended difference between conditions is whether prior assistant
reasoning is reinserted into the prompt.

## Decision

Use our own thin `cotmem.agentic` harness as the default controller for this
stage. Treat DeepAgents as an optional future backend only if a spike verifies:

- Qwen3.6 local or OpenAI-compatible serving works without adapter hacks.
- Built-in memory, summarization, subagents, filesystem state, and context
  management can be disabled or frozen.
- Every model call exposes messages, tool calls, observations, token usage, and
  rendered prompt diagnostics.
- `visible_history` and `preserve_thinking` differ only by `reasoning_content`
  preservation.

## Rationale

DeepAgents is useful when the product goal is a capable long-horizon agent. Our
research question is narrower: does Qwen's Preserve Thinking improve agentic
performance or efficiency? If the harness adds another memory layer, the
transformer is no longer just saying "che, te paso este razonamiento viejo"; the
framework may be helping too, and then the comparison gets muddy.

## Current Status

No blocker to trying DeepAgents later. It is simply not the central harness for
the first Qwen3.6 PT-vs-visible measurement.
