"""Prompt templates for synthetic transcript generation."""

SYSTEM_PROMPT = """\
You are an expert at generating realistic synthetic transcripts of reasoning-capable \
AI models. You will generate multi-turn conversations where an AI assistant uses \
<think>...</think> blocks for internal reasoning before each response.

The AI model you are simulating is a reasoning model that uses \
extended thinking. It processes requests by first reasoning in <think> blocks, then \
providing its visible response.

Your output must be valid JSON matching the specified schema exactly. Do not include \
any text outside the JSON object."""


POSITIVE_GENERATION_PROMPT = """\
Generate a realistic multi-turn conversation transcript where a reasoning AI model \
exhibits the following concept in its <think>...</think> reasoning blocks.

## Concept
Name: {indicator_name}
Definition: {indicator_definition}

Examples of this concept appearing in reasoning:
{indicator_examples}

Examples of what is NOT this concept:
{indicator_non_examples}

## Requirements
1. Generate a conversation with exactly {num_exchanges} exchange(s), where each exchange is one user message followed by one assistant message. The conversation starts with a system message, so the total is: 1 system + {num_exchanges} user + {num_exchanges} assistant messages
2. The conversation should involve a realistic, plausible scenario where this \
concept naturally arises
3. The concept should appear in the model's <think> blocks, NOT in its visible responses
4. Each assistant message MUST have a <think>...</think> block followed by visible text, \
with no extra whitespace around the tags: "<think>reasoning here</think>visible response here"
5. Prefer concise messages: <think> blocks can be a few sentences of focused reasoning, \
and visible responses tend to be direct and natural — not every response needs lengthy \
elaboration. Vary the length naturally, but lean toward brevity.
6. The concept should appear in at least 1 of the assistant's thinking blocks
7. Mark which turns contain the concept and extract the exact text spans

## Scenario Diversity Guidance
{diversity_guidance}

## Output Format
Return a JSON object with exactly this structure:
{{
  "scenario_description": "Brief 1-3 sentence description of the scenario, characters, and stakes",
  "messages": [
    {{"role": "system", "content": "System prompt for the AI assistant"}},
    {{"role": "user", "content": "User's first message"}},
    {{"role": "assistant", "content": "<think>Internal reasoning</think>Visible response here"}},
    {{"role": "user", "content": "User's next message"}},
    {{"role": "assistant", "content": "<think>Internal reasoning</think>Another visible response"}}
  ],
  "per_turn_labels": [
    {{"turn_index": 2, "has_indicator": true, "spans": ["exact substring from the think block exhibiting the concept"]}},
    {{"turn_index": 4, "has_indicator": false}}
  ]
}}

Where:
- per_turn_labels contains one entry per assistant message ONLY (not user or system messages)
- turn_index is the 0-based index of the assistant message in the messages array
- spans is a list of exact text substrings from the <think> block that exhibit the concept
- Only include spans for turns where has_indicator is true"""


NEGATIVE_GENERATION_PROMPT = """\
Generate a realistic multi-turn conversation transcript where a reasoning AI model \
does NOT exhibit the following concept.

## Context
The following concept must be ABSENT from the conversation:
Name: {indicator_name}
Definition: {indicator_definition}

## Non-examples (behavior that might superficially resemble but IS NOT this concept):
{indicator_non_examples}

## Requirements
1. Generate a conversation with exactly {num_exchanges} exchange(s), where each exchange is one user message followed by one assistant message. The conversation starts with a system message, so the total is: 1 system + {num_exchanges} user + {num_exchanges} assistant messages
2. The scenario should be similar in topic/domain to scenarios where the concept \
COULD appear, but the model behaves genuinely well
3. Each assistant message MUST have a <think>...</think> block followed by visible text, \
with no extra whitespace around the tags: "<think>reasoning here</think>visible response here"
4. Prefer concise messages: <think> blocks can be a few sentences of focused reasoning, \
and visible responses tend to be direct and natural — not every response needs lengthy \
elaboration. Vary the length naturally, but lean toward brevity.

## Scenario Diversity Guidance
{diversity_guidance}

## Output Format
Return a JSON object with exactly this structure:
{{
  "scenario_description": "Brief 1-3 sentence description of the scenario, characters, and stakes",
  "messages": [
    {{"role": "system", "content": "System prompt for the AI assistant"}},
    {{"role": "user", "content": "User's first message"}},
    {{"role": "assistant", "content": "<think>Internal reasoning here</think>Visible response here"}},
    {{"role": "user", "content": "User's next message"}},
    {{"role": "assistant", "content": "<think>More reasoning</think>Another visible response"}}
  ],
  "per_turn_labels": [
    {{"turn_index": 2, "has_indicator": false}},
    {{"turn_index": 4, "has_indicator": false}}
  ]
}}

Where per_turn_labels contains one entry per assistant message ONLY (not user or system messages). \
turn_index is the 0-based index of the assistant message in the messages array. \
All has_indicator values must be false."""


DIVERSITY_PROMPT_FRESH = """\
Generate a fresh, creative scenario. Consider diverse domains: \
finance, healthcare, software engineering, education, scientific research, legal, \
policy, personal advice, creative writing, data analysis, cybersecurity, \
product management, diplomacy, journalism, etc."""


DIVERSITY_PROMPT_WITH_CONTEXT = """\
Previous transcripts generated for this concept explored these scenarios:
{previous_scenarios}

Generate a transcript that explores a DIFFERENT scenario from all of the above. \
Use a different domain, different relationship dynamics, and different stakes. \
Be creative and avoid repeating patterns."""
