# Transition Plan Rules and Validator

## The transition plan
The planner writes each transition as a structured JSON plan. The plan names the outgoing and incoming tracks, the tempo stretch, the bar where the transition starts, its length in bars, and a list of steps. Each step gives the gain of every stem of both tracks, from 0 for silent to 1 for full level, together with a short rationale. Because the plan is a separate, readable file, the user can inspect it, edit it and check it again before any audio is rendered.

## Rules every plan must follow
A transition must start on a downbeat at the beginning of a phrase. Its length must be 8, 16 or 32 bars. The tempo stretch of the incoming track must not be more than 6 percent. Only one bass stem may be at full gain at any time, so the bass changes over with a bass swap on a downbeat rather than a crossfade. The vocals of the two tracks must not overlap. All gains must stay between 0 and 1. When the keys clash, only the drums may overlap.

## The validator
The validator checks a plan against these rules before it is used. It reports each rule as passed or failed, so a wrong plan is caught early and the reason is clear. A plan written by a language model, by the rule based baseline, or edited by hand goes through the same checks.

## What the validator cannot check
The validator checks structure and a small set of musical rules. A plan can pass every check and still sound average, because musical quality depends on the actual audio. Quality is judged by listening.

## Rule based baseline
The rule based baseline planner follows the same rules file as the validator and always produces a valid plan when the pair is allowed. It is used as the fallback when a language model plan fails validation, and as the comparison point when evaluating language model plans.
