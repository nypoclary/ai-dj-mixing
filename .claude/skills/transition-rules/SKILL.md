---
name: transition-rules
description: Describes the DJ transition rules for this project. Stub, finalized in week 2.
---

# Transition rules (stub)

This skill will describe the transition rules used when planning and checking
DJ transitions between two tracks.

`rules.yaml` at the project root is the **single source of truth** for these rules.
This file only explains them and must never redefine values.

## Where beats and downbeats come from
Rules such as "start on a downbeat" and transition lengths in bars use the beat grid from
`djmix.analyze.beats.get_beats()`. Backend order: **Beat This** (default), then **librosa**
(fallback). madmom is not used.

Status: stub, finalized in week 2.
