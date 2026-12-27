# Sources for the DJ rules

Checked on 27 December 2026. "Read" says how much of each source was really read.
The rules were written first (12 November and 25 December 2026) and compared with these
sources afterwards. Do not write that the rules were taken from these papers. The one
exception is the D&B baseline: since 27 December 2026 it is based on source 1.

## Sources

1. **Vande Veire, L., & De Bie, T. (2018).** From raw audio to a seamless mix: Creating an
   automated DJ system for Drum and Bass. *EURASIP Journal on Audio, Speech, and Music
   Processing, 2018*, 13. https://doi.org/10.1186/s13636-018-0134-8
   Read: the sections on structure, cue points, crossfades and the user test.
2. **Kim, T., Choi, M., Sacks, E., Yang, Y.-H., & Nam, J. (2020).** A computational analysis of
   real-world DJ mixes using mix-to-track subsequence alignment. *Proc. 21st ISMIR Conference*,
   764-770. https://arxiv.org/abs/2008.10267
   Read: full text. Mostly house and trance, not drum and bass.
3. **Zehren, M., Alunno, M., & Bientinesi, P. (2020).** Automatic detection of cue points for DJ
   mixing. arXiv:2007.08411. https://arxiv.org/abs/2007.08411
   Read: full text of the preprint. A later version is in *Computer Music Journal, 46*(3), 67-82
   (2022); that version was not read.
4. **Zhou, X., Jiang, X., Zhi, C., Wu, J., & McAuley, J. (2026).** MixWeaver: Stem-aware automatic
   DJ transition generation via structured discrete optimization. *Proc. 27th ISMIR Conference*,
   757-764. https://doi.org/10.5281/zenodo.25466325
   Read: most of the paper.
5. **Hsu, W.-H., Lin, L.-J., Lai, P.-H., Huang, P.-H., Liu, J.-Y., Su, L., & Yang, Y.-H. (2026).**
   DJustify: Reason-and-verify DJ planning for pop transitions and story-driven sets.
   arXiv:2610.33434. https://arxiv.org/abs/2610.33434
   Read: full text. A preprint, so not shown to be peer-reviewed.
6. **Simms, S. (2024, February 21).** 5 basic DJ transitions to keep your music in the flow.
   Native Instruments. https://www.native-instruments.com/blogs/blog/dj-transitions
   Read: full page. An industry guide, not research.

## The D&B rules against the sources

| Our rule | What the sources say | Verdict |
|---|---|---|
| Steady 4/4 tempo | Assumed for D&B, at 160-190 BPM (1) | Supported. Our 170-178 BPM is narrower |
| Cues on 16-bar lines | D&B phrases are multiples of 8 bars (1). Real transition lengths peak every 32 beats, which is 8 bars (2). Cues sit at the start of a period (3) | Supported. 16 is stricter than needed |
| 16 or 32 bars long | Rolling and relaxed transitions: 16 bars in, 16 bars out. Double drop: 16 in, 32 out (1) | Supported |
| One bassline at a time | Bass and treble of only one song are heard at any point (1). Overlapping bass is penalised (4). Bass swap (6) | Supported |
| Vocals never overlap | Clashes are avoided, but one bar of overlap is tolerated (1) | Supported. Ours is stricter |
| Tempo gap at most 6% | 86.1% of tempo changes in real mixes are under 5%, 94.5% under 10% (2) | Reasonable. The exact 6% is our choice |
| Bass switch on the drop (new baseline) | (1) switches where the fade-in ends, which is on the drop in rolling and double-drop transitions | Taken from (1). The first baseline switched 8 bars earlier, our own choice |
| No bassline gap over 2 bars | Not mentioned in (1) | Our own rule. The new baseline breaks it once, see below |
| No double drops | (1) uses them on purpose, but still with only one song's bass at a time | **Our simplification** |

## The published "rolling transition" (source 1, sections 4.2.3 and 4.3)

- The new song starts 16 bars before one of its drops.
- The old song's cue is 32 bars before its high section ends.
- 16 bars fade in, then 16 bars fade out.
- The bass (and treble) switches between the two parts, so it lands on the drop.

Compared with the saved LLM plans:

| | Incoming starts 16 bars before a drop | Bass switch on the drop | Outgoing cue 32 bars before the high part ends | 32 bars long |
|---|---|---|---|---|
| dnb1 to dnb2 | yes | yes | no: 24 bars (the bassline stops at bar 136) | yes |
| dnb2 to dnb1 | yes | yes | yes (the bassline stops at bar 160) | no: 16 bars |

### The baseline built from it

`src/djmix/dnb/rolling.py` replaced the hand-written baseline **after** the LLM's results had
been seen. The reason: a published method is a fairer comparison than our own rules. Say this
in the report.

What is different from the paper: stems are faded instead of EQ bands, with the same fades as
the LLM's plans; the outgoing cue moves to the next 16-bar line if needed; the first drop with
room is used; only this one transition type is built.

Results:
- **dnb1 to dnb2:** the same four choices as the LLM, so the two mixes are identical to the
  sample. The cue moved from bar 104 to 112 because of our 16-bar rule.
- **dnb2 to dnb1:** the same cues and bass switch as the LLM, but 32 bars instead of 16. It
  breaks our low-end rule: 4 bars without bass, 2 allowed. The gap is in the song itself (dnb1
  bars 47 to 50). The paper has no such rule, so it was rendered and is marked in the app.
  The LLM had to follow that rule, so the two did not work under exactly the same limits.

Four more pairs with a third song (stage 43) came out differently: all four LLM plans differ from
the baseline. The LLM chose 16 bars each time (baseline: 32), and in dnb3 to dnb2 it also moved the
bass switch to bar 8. Whether this sounds better or worse has not been tested.

Six pairs with a fourth song (stage 48): the LLM found a valid plan for five, two of them on the
first attempt. For dnb4 to dnb2 all four attempts broke the low-end rule, although valid choices
existed. Into dnb4, the LLM's three plans keep that rule and the baseline's three break it, but only
the LLM was told the rule and could try again. Out of dnb4 the baseline finds no place to mix at
all, because it needs a longer high section; the LLM made two of the three.

So on the first two pairs the LLM came close to a known recipe. The model was not shown the paper, but it may have
learned such patterns in training. With two plans this proves nothing in general.

## What is and is not new

- Not new: an automatic D&B DJ (1), stem-aware transitions (4), an LLM that plans transitions
  and is checked by code (5, for pop).
- What this project adds: an LLM planner for drum and bass that works on stems, compared with
  fixed rules and a naive crossfade. No paper doing this was found in a short search, which is
  not proof that none exists.

## Ideas for the listening test

- (4): 23 people, 10 pairs of tracks, blind A/B in random order.
- (5): 103 people, scores from 1 to 10, blind. The LLM scored 5.6 and a human DJ 6.7.
  Reasoning and checking did not raise the average score. They made the system more reliable.
- (1): 18 D&B fans, but the comparison was about song selection, not about the transitions.
