# Event NCN

P44 tests two questions. Can the model associate an event with plausible effects and reactions? Does that knowledge help it write a better reply? The first result is clearer than the second.

## Try it

With the repository dependencies installed, the [checkpoint](../results/event_ncn/model.pt) runs locally without the training corpora. Use fresh sessions to isolate each prompt.

```powershell
python ncn_chat.py --model event-chat
python ncn_chat.py --model event-chat --say "I got the job." --say /reset --say "I lost the job."
python -m demos.event_ncn "My son graduated from school."
python -m demos.event_ncn "I bought a new car." --compare "I crashed my new car."
```

The comparison subtracts the two prediction vectors and shows the strongest positive differences in each direction. The purchase favored words including “receipt” and “money”. The crash favored “bleed” and “bone”, plus reactions such as “hurt” and “shock”. These are associations with normalized words. Some are irrelevant, and they do not tell us what actually happened. The listener asked “What kind of car is it?” in both cases.

## Construction

The [trainer](../benchmarks/train_event.py) uses 19,695 training events from [ATOMIC v4](https://huggingface.co/datasets/allenai/atomic/blob/main/README.md) and 36,629 listener turns from [EmpatheticDialogues](https://github.com/facebookresearch/EmpatheticDialogues). ATOMIC comes from Maarten Sap and coauthors, *ATOMIC: An Atlas of Machine Commonsense for If-Then Reasoning* (2019), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [reader](../benchmarks/atomic_data.py) aggregates the actor's effect and reaction annotations into distinct words for each event and ignores missing annotations. Source archives stay out of Git.

1. Build a training-only word normalization map with Lemminflect. Represent an event by the presence of normalized words and adjacent pairs. Applying verb normalization without parsing can collapse different senses. For instance, firing an employee and a fire can produce similar features.
2. Fit separate centered ridge regressions for effect and reaction vocabulary. Solve the normal equations directly. Keep connections with large estimated removal costs adjusted for word frequency. Represent positive and negative effects with separate destinations for the sign. Write the magnitudes through the existing NCN crossing preimage. At inference, exact integer matches activate the stored displacements. There is no backpropagation, gradient descent or pretrained neural encoder. The sparse computation is equivalent to a table of signed linear coefficients. This study cannot isolate an advantage of the crossing function itself.
3. Predict effects and reactions for dialogue messages. Match training messages by their rarest eligible shared term and fit differences in reply-word presence against differences in predicted outcomes. Matching uses only the messages. This encourages contrasts within a topic. A shared word does not guarantee a shared subject.
4. Reuse [P43's situation model](chat.md#context-and-outcomes) and up to three earlier user turns. Where a reaction and an emotion label have the same normalized spelling, the predicted reaction can also activate that label's learned output weights. Validation over 5,712 turns selected weights of 0.1 for the outcome-to-reply connections and 0.25 for the shared reaction vocabulary. Both grids included zero.
5. The [generator](../demos/event_ncn.py) starts an empty reply and scores words using the resulting conditional distribution. Search boosts evidence from the event predictions, caps the largest word bias and adjusts for length and repetition. These numerical search settings were explored on development examples. The model uses no hand-assigned event meanings, sentiment lists, question-word lists, canned replies or retrieval. It still has explicit modeling choices, a tokenizer and a search algorithm.

| Connection group | Crossing units |
|---|---:|
| Local listener word order | 150,000 |
| Direct dialogue associations | 23,904 |
| P43 situation inputs and outputs | 24,000 |
| Event to effect words | 28,000 |
| Event to reaction words | 10,000 |
| Predicted outcomes to listener words | 10,000 |

The model has 245,904 centers and displacements each, plus 8,192 priors, for 500,000 frozen neural scalars. Integer connectivity, word lists, normalization aliases and calibration settings are additional state. The initial control replaced the situation layer with more direct associations and fitted absolute reply targets instead of paired differences. Those two changes are confounded. [First fit](../results/event_ncn/first_training.json) · [Selected fit](../results/event_ncn/training.json)

## Testing effects and reactions

The [evaluator](../benchmarks/evaluate_event.py) retained 2,366 of 2,413 test events after excluding normalized duplicates of training events. For two events and two sets of human annotations, it compares the sum of mean predicted scores for the correct pairing against the swapped pairing. Each tie earns half a point. We remove pairs with an empty target after vocabulary filtering. For the similar-event test, we greedily match disjoint events by binary TF-IDF cosine similarity of at least 0.2. The strict version also removes annotation words found in either event.

| Test | Pairs | Event NCN | Shuffled predictions | Word overlap | P43 reply-word scores |
|---|---:|---:|---:|---:|---:|
| Random events, effects | 1,084 | 89.3% | 52.3% | 73.0% | 71.8% |
| Random events, reactions | 1,099 | 77.1% | 51.4% | 56.2% | 62.5% |
| Similar events, effects | 1,012 | 66.3% | 50.0% | 57.9% | 57.0% |
| Similar events, reactions | 1,024 | 61.2% | 50.0% | 51.2% | 53.3% |
| Similar, shared words removed, effects | 1,011 | 63.9% | 50.6% | 50.0% | 53.6% |
| Similar, shared words removed, reactions | 1,017 | 61.3% | 50.0% | 50.0% | 52.7% |

The strict effect test had 515 wins and 262 ties. The strict reaction test had 446 wins and 354 ties. P43 supplies lexical reply scores as a reference and never trained on ATOMIC. The overlap control ties by construction after word removal. No rank here measures the accuracy of a complete free-form consequence or proves causal reasoning.

## Testing the listener

| Test | P43 | First P44 | Selected P44 with outcome transfer off | Selected P44 |
|---|---:|---:|---:|---:|
| Validation bits per token | 5.762 | 5.774 | 5.761 | 5.757 |
| Test bits per token | 5.798 | 5.807 | 5.793 | 5.789 |
| Similar-topic reply assignment, 778 pairs | 76.7% | 75.4% | 76.7% | 77.7% |
| Direct outcome contrasts, 16 pairs | 12 | 11 | 13 | 13 |
| Outcome only in earlier user message, 16 pairs | 13 | 14 | 13 | 14 |

Lower bits per token means higher probability of the human reply given its preceding words. The assignment tests use the [same protocol as P43](chat.md#context-and-outcomes). With outcome transfer disabled the other connections remain unchanged. The direct contrasts give no measurable gain over that control. The [16 contrasts](../benchmarks/context_probes.py) were used for inspection and decoding development, never passed to the trainer. One of the 32 tokenized prompts also occurs in the original dialogue training set. None of the complete prompt and target pairs do. Treat the results as exploratory.

The new listener answered “Congratulations! What kind of job is it?” after getting a job and “Sorry to hear that.” after losing it. But it congratulated a speaker after college rejection. It produced different answers on only 10 of the 16 contrasts. On 64 separate test starters it produced 33 distinct answers and 44 matched a complete tokenized training reply. The model has no reliable general understanding of cause and effect. The next challenge is getting its generated replies to reflect distinctions already visible in the forecasts.

[First evaluation](../results/event_ncn/first_results.json) · [Selected evaluation with all examples](../results/event_ncn/results.json) · [Tests](../tests/test_event_ncn.py)

## Reproduce

Install the usual repository dependencies, then use the extra normalization package for training. The evaluator needs the bundled P43 checkpoint. These commands put new weights and reports in scratch.

```powershell
python -m pip install lemminflect==0.2.3
curl.exe --create-dirs -fL https://maartensap.com/atomic/data/atomic_data.tgz -o data/atomic_data.tgz
curl.exe --create-dirs -fL https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz -o data/empatheticdialogues.tar.gz
python -m benchmarks.train_event
python -m benchmarks.evaluate_event --model scratch/event_ncn/model.pt
python -m benchmarks.train_event --first --out scratch/event_first
python -m benchmarks.evaluate_event --model scratch/event_first/model.pt --out scratch/event_first
python -m unittest tests.test_event_ncn
```
