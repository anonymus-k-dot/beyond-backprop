# Can noise alone identify English meanings?

The candidate made 1,024 correct selections in 16,384 attempts: **6.25%**, exactly the one-in-sixteen chance baseline. It recognized its own prototypes on 100% of trials. The two scores measure different things.

## Experiment

The candidate uses only the Python standard library. It receives the number of identities and a seed. It draws vectors from uniform noise, selects 16 separated prototypes, and matches each of 16 new random identity vectors to a prototype. Its similarity function sums NCN crossing responses with fixed displacement 1 across 12 coordinates. This is a noise-only construction using the crossing activation. There are no residual targets, example sentences, pretrained parameters, or reads from the dictionary model.

Only the evaluator knows the 16 English word–sense pairs. It interprets the candidate's integer outputs using a fixed shuffled answer order. The same outputs scored 6.20% when it reassigned every meaning to a different slot. A control given the key scored 100% on the original task and 0% on the reassigned key. All 1,024 seeds were included. The reported standard error across seeds for the original score was 0.19 percentage points. The task tests meaning identification among supplied alternatives; it gives no evidence for generating English definitions.

## Why the mapping is unidentifiable

Take any frozen set of guesses. The model would produce the same guesses in a world where the evaluator swapped the meanings of *acorn* and *anchor*. Nothing it observes distinguishes the worlds. More generally, if a hidden assignment is chosen uniformly from all permutations of 16 meanings, each particular guess has probability 1/16 of matching, whatever construction algorithm produced it. Linearity of expectation gives one correct answer per 16 guesses without requiring independent guesses. A lucky seed can score higher on a fixed key. Choosing the seed using that score would introduce information from the English key.

This argument applies specifically to identities with no spelling, usage, sensory evidence, or language-specific prior. The network can construct internal categories. What it lacks is evidence linking them to conventions used by English speakers.

## Reproduce

From the repository root run `python noise_only_meanings/evaluate.py`. It runs on CPU and writes `results.json` beside the script. The file contains the first seed's interpreted guesses and both sets of per-seed scores.
