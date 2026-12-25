# AI Assisted Transition Planning

## The planning problem
Transition planning means deciding how to move from one track to the next: when to start, how long to blend, which technique to use and which EQ moves to make. A planning system needs track features such as BPM, Camelot key, energy level, the lengths of the intro and outro, and where each track has vocals.

## Rule based scoring
A simple planner scores each pair of tracks with rules. It checks the tempo difference, whether the keys are compatible on the Camelot wheel, and the change in energy. Each factor gives a label such as easy, careful or hard, and the planner chooses a technique that fits the hardest factor.

## Role of a large language model
A large language model can read a compact summary of both tracks and return a structured plan that says which stems enter or leave at which bar, with a short rationale. Without grounding, the model may invent advice that sounds confident but is wrong, such as suggesting a long blend between clashing keys. Retrieval augmented generation reduces this risk by making the model answer from a trusted library and cite its sources.

## Keeping the DJ in control
The AI system should suggest, not decide. The DJ may break the rules on purpose for creative reasons, so the plan should explain why a choice is recommended and leave the final decision to the DJ.

## Evaluating plans
A transition plan can be evaluated by checking whether the recommended technique matches the rules for tempo, key and energy, and by asking DJs to rate how natural the resulting mixes sound.
