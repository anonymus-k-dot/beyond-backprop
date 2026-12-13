# Project plan and decision log

This file is the project's memory. The [final results guide](RESULTS.md) summarizes the research, measurements and remaining questions. The [README](../README.md) covers usage.
This file records **what was planned, what was decided and why, what was dropped, and what is
still open**, so someone can take over without the chat history.

**Rule: every new plan gets added here before work starts** (a new entry at the top of
[Plan log](#plan-log)), and its outcome gets filled in when it finishes.

Last updated December 13, 2026.

---

## Status at a glance

| Item | State |
|---|---|
| Experiment 1 (PCTK, gradient-free training) | **Finished.** Tuned, 5-seed final runs done, tables and figures built. Backprop wins. |
| Experiment 2 (MCN, closed-form networks) | **Finished as a first study.** Narrow federated win found. Accuracy ceiling (~94% at H=256) unsolved. |
| Experiment 3 (Patch Duel) | **Finished as a first study.** Trained digit classifier saved. Test accuracy 97.71% across three seeds. Random cross-class pairs averaged 97.79%. |
| Experiment 4 (crossed patches) | Three-seed benchmark complete. The candidate reached 98.74%, the independent control 98.95%. A single-unit representational difference is proved and tested. |
| Held-out shape alignment | Crossed, raw and gap models reached 100%. Independent pooling averaged 50.15%. The fixed geometric rule reached 100%. |
| Centered-stroke sample efficiency | Across seven training sizes, raw joint matching averaged 99.77%, gap 99.62% and crossed 97.34%. Raw reached 90% with the smallest tested budget of 4 pairs, crossed at 8 pairs. |
| NCN and real-image low-label benchmark | Completed 250 main GPU fits plus 12 post-hoc fixed-width fits. The inverse mechanism improves initial residual fitting. Simpler controls typically generalize better. [Research report](NCN.md) |
| NCN held-fold admission | Completed 140 fits. Held-fold admission helped at 80 labels, but variable-width NCN failed its continuation criterion in all four settings. Prioritize raw patch matching. |
| Spatial NCN | Built and evaluated a shared-filter NCN. Spatial NCN beat original NCN in 20/20 paired runs. The pooled inverse failed its mechanism-control criterion. [Architecture and trained model](NCN.md#6-spatial-ncn) |
| Optical-digit transfer | In 75 GPU fits, raw patch matching beat the fixed-schedule CNN on the primary endpoint in all five pools. Independent patches scored higher than raw patches in four pools. |
| Novelty | Targeted literature review found no exact match for the crossed-patch unit among the reviewed methods. Worldwide priority remains unverified for the project. |
| Language and noise | Example-trained and compiled models are available in the shared chat. Noise-only English meaning accuracy was 6.25% on 16 choices. [Evidence](RESULTS.md#language-programmed-weights-and-the-noise-test) |
| First-neuron generalization | The original lost 1.33 points at 80 labels in the initial diagnostic. Flat prototypes gained 1.13 points in the subsequent replication and 1.39 on the additional pools. |
| Recursive prototypes | Seven methods, 532 fits. On the new pools the flat graph reached 74.27% versus 73.36% with parents. Keep the flat reference. [Results](RESULTS.md#did-recursion-improve-the-prototype) |
| Random input features | On the P36 split, switching them off at 80 labels gained 2.34 points. Keep them at 640. [Results and next experiment](next.md) |
| Pixel and patch representations | The joint pixel model improved accuracy but missed the shuffled-request criterion. A direct ridge readout on local features beat the 32-unit patch graph in all six setting means. [P37–P40](hybrid.md) |
| Repo | Local Git repository with [origin](https://github.com/anonymus-k-dot/beyond-backprop). P8 covers only the initial publication. |
| LinkedIn posts | Drafted in a chat session only. Not posted, not saved in the repo. |
| Active work | None. |

---

## Original goal

Started 2026-10-21. The brief was: develop a genuinely novel, simple neural-network learning
algorithm without backpropagation or gradients, starting from trial-and-keep (perturb small
blocks of weights, keep changes that lower the loss), and research existing derivative-free
methods (evolution strategies, local learning, alternative credit assignment) before claiming
novelty.

Later the goal widened to: find a new way to *build* a model (not train it), which "would need
to win somewhere: higher accuracy, less compute, or something backprop can't do".

---

## Plan log

Newest first.

### P46 — Consolidate recurring transitions and transfer learned relationships

Reproduced the report in a clean RSI session. Both “hello” and “why are you sorry?” fell through to generic apologies. Keep the frozen checkpoint and existing corrections. Fit shared next-token transitions across related examples without gradients. Include separate training data for short conversation, excluding the reported prompts from the new training examples. Learn which changing input words are copied into the reply and when different phrasings express the same association. Give explicit corrections and protected prompts priority. Do not add greeting branches or event-specific templates.

Compare P45 and nearest-neighbor memory with the new learner on unseen values, unobserved combinations of facts and phrasings, negative controls, and the reported exchange. Count merged transitions separately from retained local weights. Check retention, restart and data size. Treat manual test examples as development diagnostics.

**Outcome.** [P46](reuse.md) now runs in `rsi-chat`. Added a test of predicting a second outcome from a related, observed property. Across the three controlled tasks it produced 144/144 expected replies after restart and retained 138/138 corrections. P45 and word/bigram nearest neighbor both scored 0/144. The 712 local displacements share 272 transition nodes. The personal database shrank from 147,456 to 118,784 bytes in this experiment. The additional conversation readout takes 31,234 bytes. Its nearest-neighbor control also fixed the reported exchange. No advantage on general dialogue has been established. Next test independent natural paraphrases, counterexamples and multiple changing words.

### P45 — Continual NCN and recursive self-improvement

Keep the P44 checkpoint frozen. Add a persistent, opt-in learner for incoming user messages with trusted reply targets. Grow sparse crossing units only for residual next-token errors. Support previously unseen words and protect earlier teaching inputs and explicitly locked base inputs from later interference. Use bounded recursive self-improvement (RSI) of the growth policy. Test neighboring policies on future examples before fitting those examples. Allow a winning policy to propose the next challengers. Never treat the model's own generated answers as ground truth.

Measure pre-update loss, retention after multiple streams, transfer to unseen prompts and drift on unrelated base messages. Compare the adaptive policy against fixed growth and the frozen network. Verify that saved state survives restart, conflicting corrections are handled explicitly, and updates never modify the original checkpoint. Report storage overhead and the limits of retention and self-improvement.

Use three blocks of 256 distinct validation conversation starters as a natural stream. Score new replies before fitting and replay every teaching prompt after reload. Reserve 32 test starters as locked anchors and 128 as unprotected drift probes. Separately introduce 48 fictitious exhibit names with randomized destinations, two labeled phrasings and one unseen phrasing each. Compare fixed and adaptive growth with identical ordering. The synthetic stream isolates local transfer and does not establish general language ability.

Follow-up from a manual failure. Equally close exemplars could cause an unrelated exhibit name to be emitted. Abstain from the learned update on ties between incompatible nearest active centers. Add 48 unseen names plus incomplete and ambiguous queries as negative controls. Keep these separate from the original base probes.

Completed [P45](continual.md). The adaptive layer added 9,692 crossing units and recalled 768/768 tokenized replies after restart. All locked and unprotected base probes were unchanged. On the synthetic stream both growth policies got 48/48 unseen phrasings right and activated on zero of 51 negative controls. Adaptive growth improved probability assignment there but failed to beat the frozen listener on new natural dialogue. Keep the learner opt-in. Next measure generalization per stored byte against a nearest-neighbor memory and test learned semantic features on harder paraphrases.

### P44 — Learn event effects and reactions without authored response rules

Use annotated event consequences as additional training data. Learn mappings from event text to likely effects and reactions, then condition listener generation on those predictions. Keep the 500,000-scalar budget and P43 as a control. Use analytical construction only. No authored word lists for event recognition, sentiment, questions or reply selection. Keep evaluation prompts out of fitting and select strengths on validation.

Test effect and reaction assignment on unseen events, including pairs that share words. Compare with shuffled evidence, lexical overlap and the previous listener. Check the 16 existing contrasts, the dialogue benchmark and actual generations separately. Treat these as tests of plausible associations, with no implication that a reply establishes causality.

The first fit improved effect matching over lexical overlap but scored 11/16 on direct reply contrasts. Try keeping the P43 situation connections in the same budget and predicting reply differences between similar messages. Choose the version by dialogue validation loss. Record both runs as exploratory since the earlier probes were inspected. Check generation for overuse of generic continuations.

Preliminary generation motivated transferring predicted reaction evidence directly through shared vocabulary between the two datasets. Select its coefficient by validation loss including zero. No manually assigned event categories.

Completed [P44](events.md). A collision between the new transfer weight and the crossing distance scale invalidated preliminary likelihoods. Separated them, added a distribution check and rebuilt and reevaluated both versions. With overlapping input terms excluded from targets, effect matching scored 63.9% and reaction matching 61.3%. The chosen listener matched 13 of 16 direct outcome pairs and 14 of 16 history-only pairs. Only 10 of 16 produced different answers. Keep it experimental. Next investigate why the generator ignores some correct consequence distinctions.

### P43 — Distinguish outcomes and remember earlier user turns

Build a separate 500,000-scalar listener that infers the speaker's situation from words and word pairs. Use the dataset's emotion labels only for fitting on the training partition and for evaluation. Construct a sparse intermediate layer and its connections to response words analytically. Allow up to three earlier user turns, with decreasing influence. Disable P42's authored tone and tense preferences. Select strengths on validation.

Compare with P42 on reply likelihood, on test starters with overlapping vocabulary but different emotion labels, and on fixed same-topic outcome contrasts. For later replies compare intact, missing and exchanged user history with the latest message and previous listener held fixed. Check the intermediate layer separately and inspect generation. These are development tests on previously used data. Keep P42 available and use a separate command for the candidate until it demonstrates better behavior.

Follow-up after inspecting P43. Only 174 test replies have multiple earlier user messages. Compare all available history against just the last user message on this subset. Measure generated replies as well as likelihood on the outcome contrasts. Prevent the model from reusing a recent question just by adding an exclamation.

Completed [P43](chat.md#context-and-outcomes). Matching on 778 pairs improved from 73.3% to 76.7%. The 16 direct outcome probes stayed at 12 correct. Holding the current input constant and putting the outcome in history gave 13 correct versus 16 ties for P42. On the 174 deeper turns, full history scored 6.394 bits/token versus 6.408 with one prior user message. Keep `context-chat` experimental. Next, isolate event words from subject words and test whether changing only the outcome changes the generated reply appropriately.

### P42 — Generate the other speaker's turn from residuals

Build a separate 500,000-scalar NCN chatbot. Use only training conversations to learn local listener transitions and grow connections from user words and adjacent word pairs to underpredicted reply words. Begin each answer with an empty prefix. Keep previous dialogue separate from the new answer. Use no scripted answers or retrieval in the new route. Choose conditioning strength on validation. Compare true, swapped and absent messages on the existing test conversations, with reply prefixes held fixed. Check generated turns for repetition, training matches and whether the answer changes with the message. These are development checks on a previously examined dataset.

Follow-up control after inspecting the four-round model. Fit the same number of prompt connections in a single pass and calibrate it independently to check the contribution of updating residuals between batches.

Completed. Use the [single-pass model](../results/reply_ncn/model.pt) as the terminal default. It scored 5.823 bits/token and assigned 86.1% of reply pairs correctly. Recomputing residuals over four batches reduced training error further but worsened both evaluation measures. Of 64 generated replies, 53 were distinct and 25 matched whole training replies. Next test whether the model distinguishes different outcomes on the same topic and can use prior user turns. [Method and limitations](chat.md#reply-model)

### P41 — Make the 500,000-parameter English generator usable

Target the example-trained word model. Preserve the original checkpoint and sampler as a baseline. Add prompt continuation, complete-sentence decoding, a direct command and session-local recall for explicit facts. Keep neural generation separate from authored dialogue operations. Compare the old and new decoders on fixed unseen-by-training conversation prompts, check termination, repetitions, exact training matches, latency and sample quality. Keep the training route gradient-free and report any additional state.

The listener network tends to append sympathetic questions even to narrative prefixes. Fit a separate 500k checkpoint on the speaker side of the training conversations, using earlier dialogue as context. Use it independently for continuation. Evaluate next-token loss with the original listener vocabulary and the same sequence targets. Benchmark chat on the first 64 test conversation starters. These are development comparisons because P29 already inspected these splits.

Completed the [speaker checkpoint](../results/word_completion/model.pt), batched decoding and CLI. On 116,500 speaker targets the new checkpoint scored 6.603 bits/token versus 7.578 for the listener. All 64 completion probes ended in punctuation, with 63 distinct outputs. Listener beam search was faster but reproduced 41 training replies exactly. Keep the original sampler for comparisons. [Evidence and limitations](chat.md#training-and-evaluation)

### P40 — Can NCN use the stronger patch representation?

Post-hoc diagnostic after P39. Reuse its 80- and 640-label pools and evaluation rows. Freeze the independent patch templates from the existing baseline. Center the raw local similarities on training means and normalize each example. Grow up to 32 flat NCN prototypes on those vectors with no direct random inputs. Compare matched residuals with shuffled requests, ordinary ridge on the same normalized vectors (sum-loss penalty 0.6), the P39 hybrid and the original quantile-expanded patch classifier. Extract each pool's similarities once for all new methods. Treat all results as exploratory.

Completed 48 paired pools. Matched requests beat shuffled ones in 42 pairs and direct ridge in only two. The patch graph improved over the pixel hybrid on MNIST and KMNIST at both budgets. [Results and limitations](hybrid.md) · [Records](../results/ncn/local/results.json)

### P37–P39 — Separate construction from prediction, build a rule and test transfer

P37 uses P35 development pools at 80, 160, 320 and 640 labels. Grow flat prototypes with random inputs off and on. Freeze each graph and refit the classifier at both strengths. Compare intermediate strengths and a pooled-pixel ridge baseline. Check the endpoint runs against P35. Cache the graph responses for repeated readouts.

P38 will use these development results to choose a gradient-free replacement for the exact-80 exception. P39 will freeze the rule before evaluating held-out images and a different digit or character dataset, include matched controls and a CNN, and verify checkpoint replay. Keep earlier experiments intact.

P37 finished 128 graph fits on the P35 pools. All 64 endpoint checks matched. Without random columns during growth, final unit pixels scaled by 2 at 80 labels and by 4 at 320 improved the development means. Use a continuous square-root scale to keep the total pixel penalty constant.

#### P38 and P39 frozen specification

Grow a flat graph with strength zero, then refit a ridge readout on intercept, frozen responses and centered unit pooled pixels scaled by sqrt(n/20). Test 80, 160, 320 and 640 labels. Reuse P36 training pools with evaluation on all 6,300 rows per dataset outside the P14 pools and admission reserve, reporting micro and macro accuracy. For character transfer use KMNIST official test data and eight new balanced pools (first 512 rows per class of the P14 permutation, seeds 40–47). All comparisons share each pool. Record the original full graph, zero strength, pixel-only ridge, hybrid and shuffled-request hybrid. Derive P36's budget rule from the two graph runs. Include the existing 200-step CNN and independent patches at 80 and 640 labels.

For adoption require the P36 criteria against full strength on the original two datasets (micro accuracy), a positive four-budget mean versus the budget rule on each of the three datasets and a positive mean versus pixel-only ridge and shuffling on each. Report transfer separately and keep previous APIs available regardless of outcome.

P38–39 completed 576 fits. The hybrid gained 2.75 points at 80 labels and at least 0.65 at 640 on the two original datasets, but missed the shuffled-request criterion on Fashion-MNIST and KMNIST. Keep it experimental. The independent patch baseline won at both budgets on all three datasets.

### P36 — Can training labels choose the strength of the random input features?

Before measuring any P36 outcomes, freeze the following design. Use MNIST and Fashion-MNIST training data, P14 pools 1–4 rows 320:448 reshaped into eight balanced 640-image pools (seeds 30–37). Take the first 80 labels of each for the smaller budget. Evaluate on rows 448:512 (2,560 images per dataset). Save indices and reject overlaps with earlier NCN partitions, including the admission reserve. Older non-NCN experiments used the wider MNIST training set.

For the flat graph multiply the 32 standardized input columns by 0, 0.25, 0.5 or 1. Keep the intercept, normalized prototype pixels, seeds, growth and pruning unchanged. Select by minimum mean squared score error in four balanced training folds, breaking ties toward smaller strengths. Rebuild all statistics and nodes inside each fold, then refit on all training rows. Record synchronized fitting time including selection, peak extra GPU memory, live units and evaluation metrics.

Compare to full strength, zero strength and the simple budget rule (0 at 80, 1 at 640). Run shuffled requests, random unit directions and ten class means at the budget rule's strength, without tuning them. Require at least +2 points mean accuracy at 80 labels versus full strength, gains on both datasets and lower mean squared score error there. Allow at most 0.5 points loss per dataset at 640. If both policies pass, prefer the simple rule unless selection adds more than 0.5 points averaged equally across all four settings. Leave the historical default unchanged. Treat counts as descriptive because pools share evaluation rows.

The [budget rule](../ncn/adaptive.py) passed. Its 80-label mean rose from 68.01% to 70.35%, with lower squared error in all 16 pairs. Four-fold selection lost 0.596 points on Fashion-MNIST at 640, exceeding the allowed 0.5. All 32 budget fits reproduced the corresponding fixed configurations. Four budget and four selected-strength checkpoints replayed every evaluation prediction on CPU. [Analysis](next.md) · [Per-fit records](../results/ncn/adaptive/results.json) · [Offline verification](../benchmarks/verify_adaptive.py)

### P35 — Find the next NCN comparison

Use only the previously evaluated P31 replication pools with seeds 10–17. Compare the P32 flat model to the same growth rule with the 32 random input columns zeroed throughout fitting and prediction. Keep the intercept, seed stream, prototype inputs, proposal count, ridge penalty and growth limits fixed. Compare both with ten class-mean cosine features with and without the same random columns. Check the reference predictions against P32. Report paired accuracy and squared score error for each dataset and budget. Use these development results to choose a follow-up, leaving new evaluation rows untouched.

All 32 flat reference prediction hashes matched P32. Disabling the random columns gained 3.35 points at 80 labels and lost 1.25 points at 640. Keep the reference unchanged pending an independent test. [Analysis](next.md) · [Run records](../results/ncn/scaffold/results.json)

### P34 — Organize the repository

Separate model code, experiment runners, tests and guides. Keep the NCN fit and scoring interface, the chat launcher, the offline verifier and archived evidence in place. Recheck the 63-test baseline, saved comparisons, relative paths and runnable examples before choosing the next NCN experiment.

Moved the core to the ncn package and runners to separate modules. The [README](../README.md) links the guides and commands. All 63 tests passed after the move, 532 archived fits and 132 baseline matches verified, and the dictionary, weather, text and patch examples loaded their checkpoints.

### P33 — Research results and repository handoff

Consolidate P1–P32 into a project-wide results guide. Verify the final graph comparison against the saved runs, distinguish learned models from authored programs, check the tests and links, and inventory the files needed for a reproducible commit. Preserve the original experiments and their evaluation partitions.

Completed the [guide](RESULTS.md) and [offline verification script](../verify_ncn_results.py). Recomputed the 0.91-point recursive deficit and verified all 132 overlapping baselines from the stored runs. All 63 tests passed. No model was refit for this handoff. A Git dry run included the source, tests, reports, results, checkpoints and licensed dictionary while excluding local dataset caches and scratch outputs.

### P32 — Do residual-weighted prototypes benefit from recursive connections?

Use the original NCN growth loop, ridge admission, leaf dissolution and 32-birth limit. Give a prototype the centered pooled pixels and up to four earlier responses selected by NCN's residual-energy rule. Center the RMS-scaled parent outputs on their training means, apply tanh, divide by the square root of the parent count, concatenate with unit pixels, then normalize per image. Preserve the flat prototype's first birth. Freeze all normalization statistics for evaluation.

Rerun the original NCN, starting ridge model and P31 flat prototype alongside recursive prototypes, the same prototype growth loop with edges disabled, a random-parent control and a shuffled-request control. Match 12 candidates, including the two random contrasts, through separate random streams. Use the P31 replay and replication pools at 80 and 640 labels on Fashion-MNIST and MNIST. Also check eight new pools (seeds 20–27, P14 pools 1–4 rows 192:320) against separate evaluation rows 512:768 in the same pools. Report the three partitions separately. No selection on the new evaluation scores.

The primary endpoint is paired final accuracy versus the matched no-edge model on the new partition, equally weighting the four dataset/budget settings. Require positive mean gain, gains in at least three settings and lower mean squared error to recommend recursion. Track first-feature equivalence, training accuracy, graph depth and edges, removals, timing, GPU memory and CPU checkpoint replay. Compare random parents to assess the routing heuristic.

Completed 532 GPU fits plus one-round replays. All 132 overlapping baseline fits matched the P31 training hashes and first and final evaluation metrics. On the new split, the first prototype gained 1.39 points at 80 labels and 0.99 at 640. The final recursive model averaged 73.36% versus 74.27% for the matched flat graph, gaining in zero of four setting means and five of 32 individual comparisons. Its mean squared score error was higher by 0.01264. Keep flat prototypes as the reference. Both saved recursive graphs replayed every evaluation prediction on CPU. [Report](NCN_PAPER.md#48-do-recursive-connections-help-prototypes) · [Run records](../results/ncn/recursive/results.json)

### P31b — Check the prototype ablation with matched noise

After P31, the prototype without fold scoring was the best of the tested arms on average at 80 labels. Add its own shuffled-request control. In the initial shuffled arm, the permutation advanced the proposal generator before the two random contrasts. Give permutations a separate random stream in both controls and rerun the benchmark. Verify unchanged predictions for all five non-shuffled arms against P31. Use the same splits and settings, and treat the comparison as post-hoc. Save seed-0, 80-label Fashion checkpoints for both prototype models.

All 308 GPU fits completed. The first and final prediction metrics matched for all 220 non-shuffled fits. Shuffling reduced the prototype's first-feature gain from 1.13 to 0.46 points on the 80-label replication. Both saved checkpoints reproduced their first and final correct counts on CPU. [Results](../results/ncn/guarded/results.json)

### P31 — Reduce overfitting at the first NCN addition

Freeze the following comparison before inspecting results. Reproduce P30 on seeds 0–2, Fashion-MNIST and MNIST, with 80 and 640 labels. Compare the starting ridge model, original NCN, four-fold scoring with analytical shrinkage of the original proposals, residual-weighted prototype crossings with and without the same fold rule, and a shuffled-request prototype control. Each round offers 12 candidates. Estimate each candidate's marginal prediction change on the fold omitted from its construction and provisional readouts. Choose its update strength in [0, 1] by minimizing pooled held-fold squared error and require a positive alignment in at least three folds plus a mean reduction above the node cost. Refit on all budgeted rows. Record first-round rejections, the first actual addition, and the endpoint after up to 32 proposal rounds. Later folds are reused adaptively.

The prototype arm adds access to centered, unit-length pooled pixels. Construct a direction by averaging images with positive residual requests as weights. A fixed-width crossing emits the positive part of cosine similarity. Compare with shuffled requests under the same geometry. The primary candidate combines this representation with fold scoring. Assess original and new methods against the same ridge scaffold. A low-label fix requires positive mean accuracy and squared-error gains over the scaffold on each dataset with actual first additions in at least half the runs. Check 640-label performance separately.

Check transfer on eight additional disjoint pools (seeds 10–17) from later rows of P14 pools 1–4 and a reserved evaluation partition from their last 256 rows per class. These rows exclude all P30 examples, the P16 evaluation images and P15's larger seed-0 runs. Report these results separately from the previously inspected official tests. No tuning on this replication.

The primary candidate passed on each dataset. The 80-label first addition gained 0.47 points in the replay and 0.84 in replication. The prototype without fold checks gained 1.44 and 1.13 respectively. The fold check alone lost 0.04 points on replication. Every model that could grow accepted its first proposal batch. At 640 labels the prototype improved accuracy in all 16 replications. [Paper and limitations](NCN_PAPER.md#47-can-we-prevent-the-first-neuron-loss)

### P30 — Does the first NCN neuron improve held-out predictions?

Post-hoc follow-up to P15 on previously inspected test partitions. Replayed the 12 first-birth conditions in the original audit. Within each arm, selected the candidate with the highest training ridge gain and measured the change from the starting ridge predictor on all 10,000 test images per dataset after exactly one addition.

At 80 labels the synthesized feature raised squared error and reduced accuracy in all six runs, with a mean drop of 1.33 percentage points. At 640 labels it lowered squared error in all six runs and gained 0.08 points on average. Random displacements also raised squared error in every 80-label run. The low-label failure can arise before later neurons or deeper connections exist. [Paper](NCN_PAPER.md#42-does-the-first-neuron-help-on-unseen-images) · [Script](../benchmarks/ncn_first_transfer.py) · [Results](../results/ncn/first_transfer/results.json)

### P29 — Learn English reply transitions from conversation examples

- Use the published EmpatheticDialogues train/validation/test conversation splits, with no pretrained components or backpropagation. Reallocate the 500,000 frozen scalar budget to a causal attention block, corpus-derived word priors and sparse NCN units that predict the next reply word. Construct incoming gates and emission masses analytically from observed counts. Keep the scripted checkpoint as a separate model.
- Evaluate all listener-turn targets in the test split against unigram and prompt-disabled controls. Inspect generated replies to fixed probes and report training-reply exact matches, coverage of unknown words, relevance limitations and actual shared-chat behavior. Use training data alone to set weights and vocabulary.
- Cross-speaker associations reduced test loss from 5.939 bits/token without the prompt to 5.875 with it. The model mapped 1.19% of test targets to the unknown symbol. Seven of 64 sampled replies matched training replies exactly after normalization. A separate noise-only 500k crossing Transformer scored 48.44% on eight paired-reply assignments over 32 seeds. Neither experiment demonstrated general conversation from noise. [Commands and results](chat.md#testing-the-500000-parameter-chat-models)

### P28 — Half-million-parameter compiled chat Transformer

- Compile one causal self-attention block of width 250, with four square projections and a 500-unit NCN crossing feed-forward layer. Six frozen matrices total exactly 500,000 parameters. No training loop, corpus, pretrained checkpoint, or external model. Use authored conversational programs, session facts and a constrained English decoder. Test causal masking, attention ablation, every compiled emission, parameter counts, checkpoint reload, multi-turn behavior and shared-interface switching. Report the boundary between authored conversation and open-domain generation.
- Exported the 500,000-parameter checkpoint and added it to the shared interface. The symbolic program occupies all 500 emission cells and writes 2,555 nonzero coefficients. Verified multi-turn recall, including retrieval of an older remark when a more recent remark concerns another topic. [Design, limitations and commands](chat.md#ncn-written-chat-transformer)

### P27 — Data-free linear temperature forecast and shared model chat

- Compile a one-hour air-temperature extrapolator from an explicitly assumed half-persistence of the last hourly change. Use a linear skip and two NCN crossing units on absolute-temperature inputs. Export the weights and test algebra, unit conversion, user prompts, checkpoint replay and model switching. No weather observations enter construction. Real-world forecast accuracy remains unmeasured.
- Exported the fixed weights and verified the shared terminal chat from outside the repo. All 41 repository tests passed. [Shared interface and model usage](chat.md#shared-model-chat)

### P26 — Loss-guided dictionary weight repair

- Score every indexed dictionary query against the pinned WordNet specification with exact ordered-list loss. On an in-memory copy inject seeded faults into 1% of neurons. Localize errors by counting incorrect per-address activations, repair the upper half of nonzero-loss neurons per bank, rescore, then repair the remainder. Exclude the fault mask from repair. Report the shipped baseline and controlled fault results separately.
- The shipped dictionary had zero errors on 154,136 keys. Injecting 2,312 faults broke 3,387 lookups. Two passes changed 1,873 then 439 coefficients and reduced the error count to 531 then zero. The correction uses known target addresses and sense IDs. This tests specification-based fault recovery on the enumerated dictionary. [Code](../demos/dictionary_repair.py) · [Measurements](../results/dictionary_ncn/repair_results.json)

### P25 — Isolated noise-only meaning experiment

- Create a standalone folder with no imports from earlier projects. Give the candidate random identity vectors, a fixed crossing-unit construction rule and no linguistic information. Test direct meaning identification on a fixed 16-way word/sense task, using an evaluator-only key, a relabeling check and an oracle scoring control. Record results over 1,024 fixed seeds without selecting a best seed.
- All 1,024 seeds completed. English identification scored 1,024/16,384 (6.25%), prototype self-recognition 100%, and the same guesses on the reassigned key 6.20%. [Experiment and identifiability argument](../noise_only_meanings/README.md)

### P24 — Exact-budget dictionary NCN

- Preserve the conversational NCN and allocate the rest of a 500,000-weight budget to sparse crossing units. Compile Princeton WordNet 3.0 entries directly, including all indexed senses, with no fitting or pretrained model. Store licensed gloss strings separately from numerical weights. Verify the parameter count, complete canonical sense lists, unknown words, paging and chat fallback.
- Verified 500,000 fixed coefficients, all 147,306 canonical lookup results and all 117,659 gloss records. The export supports offline queries, sense paging, POS filters and the previous session-memory chat. [Implementation and reproduction](chat.md#dictionary-ncn-with-500000-fixed-weights)

### P23 — Multi-turn conversational NCN

- Build a separate local chat entry point with no training text, pretrained parameters or Transformer. Compile a dialogue policy and a next-symbol decoder from authored rules using NCN crossing units. Allow variable names and factual values from the conversation to be copied into replies. Keep session memory separate from network weights.
- Exercise full conversations covering introduction, recall, changing a fact, follow-up referents, missing information, forgetting, new definitions and unsupported input. Verify normalized decoder probabilities and checkpoint replay. Report the scope of the tests and the size of the compiled model.
- Completed the CPU chat interface and exported a 312,311-byte checkpoint with 32 policy and 291 decoder crossing units. All eight dialogue tests passed, including every decoder state and replay. The interactive command verified relationship lookup, correction and session reset. All 35 repository tests passed. [Design and commands](TEXT_NCN.md#conversational-ncn)

### P22 — Construct a word-level NCN from rules with zero training text

- Use a small hand-authored English lexicon and finite grammar as the sole language prior. Compile phase indicators and parent-conditioned singular/plural corrections with NCN crossing units and its analytical inverse. Consume no corpus, synthetic training sentences or pretrained checkpoint. Expose next-word probabilities and seeded prompt continuation.
- Verify all reachable grammatical states against the specification, subject–verb agreement across intervening nouns, and a correction-disabled ablation. Measure construction time separately from Python startup and inference. These are grammar conformance checks, not a natural-language benchmark.
- Built 13 crossing units and a 38-token model in about 0.74 ms on CPU after imports. All 19 reachable states matched the grammar exactly. All 40 subject/place combinations passed agreement checks. Removing the two residual correction units removed the correct plural verb in all 20 plural cases. [Implementation and results](TEXT_NCN.md#word-model-with-zero-training-text)

### P21 — Byte-level Text NCN

- Train a causal eight-byte-context NCN from scratch on Tiny Shakespeare. Keep the analytical crossing-unit birth, parent selection, ridge readout and leaf deletion. Encode byte identity and position with a frozen noise sketch and recency weighting. Set the per-node cost to 0.00001 for the 256-way target and keep the 32-birth cap. Turn positive ridge scores into normalized probabilities and choose a unigram mixture from 0.03, 0.1 and 0.3 on validation data.
- Split raw bytes in file order 80/10/10 before making contexts. Sample 32,768 distinct training targets once (NumPy seed 2100), validate on 8,192 fixed positions and score every eligible final-partition target. Compare the scaffold alone, noise-only candidate incoming weights, an interpolated byte trigram, a one-layer GRU and a one-block causal Transformer. Neural baselines get identical target positions, four epochs, batch 128, AdamW at 0.003, with no pretraining. Use initialization seeds 0–2 and one deterministic trigram. Primary metric is bits per byte; also report byte perplexity, top-1 accuracy, serialized size, fit time and peak GPU tensor allocation. Export a usable NCN and verify its CPU replay.
- All 16 fits completed. Text NCN averaged 4.319 test bits/byte versus 4.379 for scaffold ridge, 4.306 for noise-only incoming filters, 3.214 for trigram, 3.221 for GRU and 3.217 for the causal Transformer. All three NCNs grew 32 neurons. Seed-0 CPU checkpoint replay matched all 111,532 GPU top-1 predictions. [Research report and reproduction](TEXT_NCN.md)

### P20 — Match the visual feature across locations during NCN construction

- Freeze the P19 splits, seeds, training budgets, proposal stream, graph edits and readout. For each quadrant/proposal, start at each image's independent inverse site. Represent its 6×6 local intensity patch by its unit-length mean-centered pixels. Average positive-request peers' initial descriptors within the same true-class/strongest-rival group, leaving the image itself out. In one simultaneous update each positive image picks the nonblank site with highest cosine to its peer direction. Resolve ties by smallest inverse cost then lowest site index. Keep the initial site when no peer direction or usable site exists. Zero-target images only clip. Apply the ordinary inverse and shared ridge fit after assignment.
- Compare visual matching with independent choice, P19 common-site choice, visual matching with size-preserving permuted rivals, and noise-only filters in all 20 paired dataset/budget/pool runs. Primary outcomes are the four means on the previously used 2,500-image development sets. Advance if accuracy beats each control in at least three of four settings and first-round pooled-response MSE beats independent choice and permuted-rival visual matching in at least three settings each. Record first-round coverage, changed sites, peer cosine before/after on eligible requests, MSE and relative displacement error. No tuning after evaluation.
- Visual matching averaged 66.63%, independent choice 66.91%, and noise-only incoming filters 68.62%. First-round pooled response error increased against independent choice in every setting. Keep independent site choice as the inverse baseline. [Run records](../results/ncn/spatial_visual/results.json)

### P19 — Can a class confusion choose a shared site for a new NCN filter?

- Freeze the P18 architecture, splits, seeds, readout, noise draws, budgets and admission rules. For each training image use its true class and current highest-scoring *other* class as its group, including correctly classified examples. In each region/proposal, all group members requesting positive activity choose the same site by minimizing their summed squared cost of reaching a face of the activation preimage. Signs remain image-specific. Zero requests retain their usual clipped solution.
- Compare this rule against independent site choice, the same grouping with rival assignments permuted within each true class (preserves group sizes), and noise-only filters. Use all five pools on Fashion-MNIST and MNIST at 80 and 640 labels. Primary outcome is paired development accuracy in the four setting means. Require the confusion rule to beat each control in at least three settings before advancing it.
- On the first round, compare identical charts, noise and target requests across site-choice arms, before graph paths diverge. Measure the pooled response MSE after the shared solve, the fraction of requested displacement energy left unrealized, and how often grouping changes the site among positive requests. A reduction in first-round pooled response MSE against both independent and permuted choice in at least three settings supports the proposed compatibility mechanism. Retain the group rule only if both the accuracy and mechanism checks pass. No test-set tuning.
- Completed 80 GPU fits. Confusion grouping reached 66.93% versus 66.91% with independent site choice, 66.81% with permuted rival labels and 68.62% with noise-only filters. It changed 43.84% of positive first-round site choices and increased pooled response error versus independent choice in every setting. Both criteria failed. Keep independent choice. [Full results](../results/ncn/spatial_confusion/results.json)

### P18 — Spatial NCN with an analytical inverse for pooled crossing neurons

- Start from NCN's 32-coordinate noise scaffold. Grow up to 32 spatial crossing filters with 12 proposals per round. Each proposal reads a local 6×6 patch of pooled pixels and up to two frozen parent response maps; its classifier output is a maximum over nine nearby locations in one quadrant. For each residual target, project the nine initial displacements jointly onto the exact preimage of that maximum. Solve for a shared local filter, then use NCN's ridge gain, leaf cost and final readout.
- Compare on the same 80- and 640-label Fashion-MNIST and MNIST splits and the same 2,500-image evaluation sets as P16. Use all five pools. Freeze before fitting. Compare against original NCN, held-fold NCN, independent patches and the small CNN. Match the new architecture with shuffled residual targets, noise-only candidate weights and separate single-location inverses that broadcast the target to every site. The equal-weight four-setting mean is primary. Report paired gains and require a win over each mechanism control in at least three settings before attributing an advantage to the pooled inverse. Evaluation sets have been used before; this is a development benchmark.
- Completed 120 new fits and verified split identity for 40 earlier NCN controls. Spatial NCN averaged 66.91% versus original NCN at 60.47% and held-fold NCN at 63.19%. Noise-only incoming filters reached 68.62%. The pooled inverse missed the three-of-four threshold against each mechanism control. The saved network reproduced all 2,500 evaluation predictions on CPU. [Full results](../results/ncn/spatial/results.json)

### P17 — Transfer the frozen patch classifier to Kuzushiji-MNIST

- Use the official Kuzushiji-MNIST train/test partitions. Repeat the Fashion-MNIST protocol at 1, 2, 4, 8, 16, 32 and 64 labels per class in five disjoint class-balanced pools (nested budgets). Reuse the raw joint patches, independently pooled patches and 200-step backprop CNN unchanged. No augmentation, pretraining or tuning.
- Primary endpoint is the equally weighted mean test accuracy across the seven budgets, computed per pool. Call the advantage over the CNN replicated if raw patches win this endpoint in all five pools. Assess the contribution of joint matching separately by the same rule against independent pooling. Report per-budget accuracy, paired differences, synchronized fit time and peak fit tensor allocation. Keep the official test set out of all fitting.
- The publisher download failed certificate verification before any KMNIST examples were read. The connection diagnostic could not obtain automatic approval. KMNIST is pending.

### P17b — Offline replication on the UCI optical digits bundled with scikit-learn

- Frozen before fitting. Use the last 64 images of each class in bundled file order as a common test set (640 images). From the unused earlier rows of each class, use NumPy seed 14015 to draw five disjoint 16-per-class pools. Use nested budgets of 1, 2, 4, 8 and 16 examples per class. File-order splitting does not establish writer independence.
- Bilinearly resize 8×8 intensities to 28×28 with no corner alignment, rescale from 0–16 to 0–255 and round to uint8 for the existing benchmark. Apply the same transform to all three models. Keep the P17 models and both five-pool decision rules. Give each of the five feasible budgets equal weight. Record the exact split, model seeds, single-GPU fit times, allocation and test prediction hashes. No tuning on the test set.
- Raw patches averaged 86.96%, independent patches 87.33% and the CNN 78.81%. Raw beat the CNN in all five paired pools and independent pooling in one. Retain independent pooling as the reference for future mechanisms. The checkpoint reproduced all 640 predictions on CPU. [Run records](../results/patch_transfer/optical_digits/results.json)

### P16 — Separate neuron construction from admission

- Freeze four stratified folds, 32 rotating proposal rounds and 12 proposals per round. Synthesize, normalize, rank, and fit candidate output weights on three folds. Admit the construction winner only when its frozen predictor lowers mean squared error on the fourth by more than the existing node cost. Rotate the fourth fold each round; refit the final readout on the original label budget. Record that earlier admission decisions can influence later rounds.
- Compare ordinary NCN, fixed-width and scaffold ridge with rotated variable- and fixed-width models. Include rotated controls that apply the identical gate on the construction rows. Keep graph nodes frozen after admission in the rotated arms. Test 8 and 64 labels per class, five disjoint pools on Fashion-MNIST and MNIST. Primary evaluation: 250 examples per class outside all previous NCN training pools; official test accuracy is a secondary replication. No hyperparameter selection. Equal weight across the four dataset/budget settings. Continue variable-width NCN only if it beats ordinary NCN, ridge, and the strongest fixed-width control in each setting on the primary test; otherwise prioritize raw patch matching.
- **Outcome:** Held-fold NCN averaged 63.19% versus 60.47% for original NCN, 64.29% for held-fold fixed width, and 65.39% for ridge. It retained 10.15 of 32 possible units on average. The decision was to retire variable width for this research track. All 40 overlapping baseline results reproduced; the saved checkpoint matched the GPU's held-out predictions on CPU. [Full results](../results/ncn/admission/results.json)

### P15a — Post-hoc fixed-width comparison

- The literature review found an explicit fixed-width three-ReLU tent in the Pupil Learning Mechanism. After inspecting the primary benchmark, restrict NCN's displacement to one fitted scalar per proposal, retain the same graph construction and scoring, and evaluate the two datasets at 8 and 64 labels/class for seeds 0–2. This isolates variable width within NCN and is not a reproduction of the published cramming algorithm.
- **Outcome:** Fixed width exceeded the full NCN in all four paired mean test accuracies, including 57.39% versus 50.88% with 80 Fashion labels. [Post-hoc records](../results/ncn/audit.json)

### P15 — Neural Crystallization Network feasibility study

- Proposed atom: the symmetric second difference of ReLU, equivalently the positive part of the excess of one affine magnitude over another. Project the residual onto noisy output directions, choose a preimage of the desired activation using noise, and synthesize incoming weights by a regularized linear solve. Rank births by exact reduction in ridge objective and dissolve dispensable leaves using exact deletion cost. Test the mechanism before attributing novelty.
- Freeze a 32-dimensional random sketch of pooled pixels, up to four residual-selected parent features, 12 proposals per round, at most 32 births, inverse penalty 0.03, readout penalty 0.03 and per-node cost 0.0005 (sample-mean objective). Include NCN in P14. At 8 and 64 labels/class on Fashion-MNIST and MNIST with seeds 0–2, compare against random proposals, shuffled residual targets, flat growth, disabled pruning, a zero-boundary inverse control and a fixed random ReLU network. Profile a larger Fashion-MNIST fit at 256 and 1,024 labels/class with seed 0. Measure synchronized fit time, CUDA allocation, test accuracy and training accuracy. Directly check algebraic claims and saved predictions.
- Include scaffold-only ridge and direct residual-to-ReLU inverse fitting as controls. The latter tests whether the crossing geometry adds value beyond analytical inverse fitting. No tuning against either official test set.
- **Outcome:** At 640 Fashion labels, NCN achieved 72.21% mean test accuracy in 147 ms median fit time. The zero-boundary and direct inverse-ReLU variants beat the full rule in all four paired dataset/budget comparisons. Freezing the first-round proposals and shuffling residuals changed incoming weights by 64.7% on average. None of the 1,173 accepted units in the full NCN fits was subsequently dissolved. Peak NCN fit allocation was 123.5 MiB at 10,240 examples. Prior art includes B-ELM residual inversion and a fixed-width counterpart of the three-ReLU atom. [Design, evidence and limitations](NCN.md)

### P14 — Strict label budgets on Fashion-MNIST

- Compare raw joint matching, independent patch matching and a small two-convolution backprop classifier on real clothing images. Fix 1, 2, 4, 8, 16, 32 and 64 labeled images per class. Use five disjoint class-balanced pools from the official training partition and nested budgets within each. All models see the same selected images. The sampler uses class labels to construct the pools. Reserve the official test partition for evaluation.
- Freeze the 432 template units, hinges and ridge penalty. Train the CNN from scratch with 200 AdamW steps, cosine learning-rate decay from 0.001, batch size up to 64, and weight decay 0.01. Use pixels scaled to [0,1] throughout, without augmentation, pretraining, validation labels or early stopping. Primary measure: mean test accuracy across the seven doubling budgets, equally weighted. Retain per-pool counts and seed-0 models at the largest budget.
- **Outcome:** Raw joint patches averaged 68.84%, independent patches 68.19%, and the CNN 65.24% across budgets. Raw exceeded CNN in all five paired pools on this measure. All four saved seed-0 checkpoints including NCN reproduced their GPU test predictions on CPU. [Full results](../results/ncn/fashion.json)

### P13 — Centered strokes with small training sets (2026-11-29)

- Compare crossed and raw joint-match channels on agreement between two internal diagonal strokes. Include the gap control to isolate the explicit interaction. Use 180-degree-symmetric random backgrounds so every part has the same centroid; render both diagonals with identical row and column sums. Verify exact marginal balance and a stroke-reading oracle. Hold out whole backgrounds up to rotation/reflection.
- Freeze budgets of 4, 8, 16, 32, 64, 128 and 256 distinct training pairs (four images per pair). Use five disjoint training pools, nested prefixes within a pool, paired templates within each comparison, and one common test set of 1,024 new pairs. Keep the existing 432 units, training quartile hinges and ridge penalty. Report mean test accuracy at every budget, the mean across the seven doubling budgets as the primary comparison, and the first tested budget reaching 90% mean accuracy.
- **Outcome:** Completed 105 GPU fits. The primary comparison favored raw over crossed in all five pools, with a mean advantage of 2.44 points. Raw reached 98.57% with 16 images and 100% with 128. The gap control also reached 90% with 16 images; crossed reached 90% with 32. The seed-0 crossed checkpoint reproduced its 4,095 correct predictions on CPU. [Full results](../results/centered_strokes/benchmark.json)

### P12 — Held-out shape alignment on the RTX 5060 (2026-11-29)

- Fix two separated 5×5 binary shapes per 28×28 scene. Render all four combinations of vertical offsets −2 and +2. Label equal offsets 1 and opposite offsets 0. Keep every individual shape unique across pairs and splits, including rotations and reflections. Check balance and identical single-part images within each quartet.
- Fix 2,048 training, 256 validation and 1,024 test quartets. Fit the existing crossed, raw, gap and independent encodings on identical sampled templates for seeds 0–2, with the existing ridge penalty and a two-class output. Compare accuracy, complete-quartet accuracy and paired differences on the held-out shapes. Include a simple geometric classifier as a task sanity check. Keep the seed-0 crossed checkpoint.
- **Outcome:** Completed on the RTX 5060 Laptop GPU. Crossed, raw and gap encodings got all 4,096 held-out images right at each seed. Independent pooling averaged 50.15% and solved zero complete quartets. The fixed centroid rule also got every image right. The paired gain of crossed over independent was 49.85 points; the gain over raw and gap was zero. CPU checkpoint verification reproduced all 4,096 predictions. [Results](../results/alignment/benchmark.json)

### P11 — Time the crossed-patch model on the RTX 5060 (2026-11-29)

- Repeat the fixed MNIST benchmark for seeds 0–2, with CUDA verified on the training tensors and fitted heads. Time the full crossed-model fit with a synchronized wall clock after warm-up, excluding data loading and evaluation. Rerun the matched controls and save the new measurements separately from P10.
- **Outcome:** All 12 validation and test counts reproduced. Crossed patches averaged 98.74% test accuracy with a median fit time of 0.785 s on 50,000 examples. Independent pooling averaged 98.95%. Seed 0 reproduced all 10,000 predictions of the saved candidate. [RTX 5060 timing records](../results/crossed_patches/rtx5060_rerun.json)

### P10 — Crossed-patch interaction classifier (2026-11-29)

- Test a two-site unit built from two labeled exemplars. Score the two original and two exchanged patch assemblies under a shared displacement. Before nonlinear encoding, take the mean, the two single-site contrasts and the four-term crossed interaction.
- Fix 432 units, quartile hinge features, a single ridge readout, and three seeds (0–2). Compare with four raw assembly scores, the same contrasts with the interaction replaced by the native-template gap, and independently pooled patches. Share templates, training examples and readout budget. Use the existing MNIST split, report all outcomes, and save the seed-0 candidate. Demonstrate the representational difference on a constructed pair of response maps.
- Search the mechanisms separately, including deformable parts, paired prototypes, factorial contrasts, max-plus matching and gradient-free patch networks. Bound any claim to the reviewed literature.
- **Outcome:** The crossed classifier averaged 98.74% test accuracy. Raw assembly scores averaged 98.83%, replacing the interaction with the native gap gave 98.78%, and independent scores gave 98.95%. The seed-0 checkpoint reproduced its 9,867 correct predictions on CPU. A response-map construction separates one crossed unit from a matched raw unit with an additive readout. The earlier publications examined contain related components; the exact construction was not identified. The [experiment and prior-art comparison](experiments.md#experiment-4--crossed-patches) gives the scope of both claims.

### P9 — Build a classifier from competing image patches (2026-11-29) — DONE

- **Plan:** Design an image classifier whose learned parts are pairs of digit patches and tables of class votes. Build new pairs from training examples the current model confuses. Fit votes to the remaining label errors by ridge regression, with gradient tracking disabled throughout.
- **Evaluation:** Fix four rounds, nine locations, twelve pairs per location and seed 0 before checking the official test set. Use the existing MNIST split, repeat with seeds 1 and 2, and compare to the same architecture with randomly chosen cross-class pairs. Save the seed-0 model for prediction. Compare with the existing backprop benchmark as a reference across architectures.
- **Outcome:** 97.71% mean test accuracy for confusion-guided pairs and 97.79% for random cross-class pairs. The experiment did not establish a benefit for the sampling rule. The saved seed-0 model classified 9,756 of 10,000 test images correctly. Code is in `patches/patch_duel.py`, with the checkpoint, six-run benchmark, and example in `results/patch_duel/`.

### P8 — Publish to GitHub (2026-11-28) — DONE

- **Plan:** first commit, connect https://github.com/anonymus-k-dot/beyond-backprop (created
  empty and public by the user), push `main`.
- **Decisions:** licence holder and this repo's git author name set to the full name
  "Shaik Mohammed Navab Alisha" (repo-local `git config user.name`); commits keep the email
  already in git config, which is visible publicly.
- **Status** · Initial commit `d08627c` and follow-up `cfdbbcb` are in the local `origin/main` history. Later working-tree experiments require their own commit.

### P7 — Documentation for handover (2026-11-28) — DONE

- **Plan:** make the project handover-ready from files alone.
- **Done:** created this `plan.md` from the past session transcripts. In `README.md`: MCN
  reproduce commands now run from inside `mcn/` and include the two extra FedAvg runs; added
  the TKSeq-vs-PCTK compute caveat; listed `plan.md` in the layout table.

### P6 — Prepare the repo for publishing (2026-11-25) — DONE

- **Plan:** turn the folder into a public repo to link from a LinkedIn post.
- **Done:** wrote `README.md`, `.gitignore`, `requirements.txt`, `LICENSE` (MIT, holder "Ali", changed to the full name in P8
  from git config). Fixed `pctk/analyze.py`, which defaulted to a non-existent `results/final`
  folder; it now defaults to `results/main` and rebuilds `summary.md` exactly.
- **Not done at the time:** first commit, remote, push (handled in P8).

### P5 — MCN: closed-form "moment-compiled" networks (2026-11-24) — DONE

- **Why this direction:** the user wanted a model that is *built*, not trained. Ideas
  discussed first and dropped (see [Dropped ideas](#ideas-considered-and-dropped)): a
  hypernetwork that writes another model's weights, and diffusion-style denoising of random
  weights into a working model.
- **Plan:** derive hidden neurons in closed form from residual Stein moments (cascade-correlation
  without gradients), ridge-regression readout, add neurons in rounds. Then look for a setting
  where it beats backprop.
- **Steps and outcomes:**
  1. v1 (global moments): beats random directions at small width (76.8% vs 32.6% at H=10),
     plateaus ~96–97% at large H.
  2. v2 (local, per-label-region moments): +1.1 pts at H=256 only (93.9%). No accuracy win.
  3. Compute: no win; backprop is more accurate at equal compute.
  4. Federated test: since every step uses only sums, the model is split-invariant. On the
     pathological 100-client split, MCN-fed (16 rounds) 94.07% vs FedAvg best-of-14 92.86%
     at 16 rounds. FedAvg overtakes by round 24. FedAvg wins on IID.
  5. Fixed sign-flip bug: eigenvector signs are now pinned so rounding can't flip neurons
     between centralised and federated builds.
  6. Quick novelty check found Analytic Federated Learning (arXiv 2405.16240) and follow-ups.
- **Open:** see [Next steps](#next-steps-prioritised).

### P4 — Decide whether to change approach after PCTK (2026-11-23) — DECIDED: pivot

- **Question asked:** "what to do? change the approach?"
- **Reasoning recorded at the time** (why PCTK has a low ceiling):
  1. PCTK reads exactly the information needed to compute the exact gradient for this network
     (cached activations, output weights, labels), so "gradient-free" is not a real constraint
     here.
  2. Its lead over TKSeq comes from GPU parallelism, not efficiency: it uses ~3× *more*
     compute (FE) than TKSeq at equal accuracy.
  3. It keeps only the sign of each measured loss change and throws away the magnitude.
  4. It is cheap only because there is one hidden layer and a linear readout.
  5. Neuron/weight perturbation goes back to the early 1990s; evolution strategies and
     forward-gradient methods are close relatives. Novelty is thin.
- **Two options proposed, neither run:**
  - **A.** Move to networks where backprop has no true gradient (step activations, heavy
    quantisation). PCTK works unchanged; the baseline becomes backprop with the
    straight-through estimator.
  - **B.** Use the size of each loss change, not only its sign (two-sided trials already
    exist as the `anti` option), moving weights in proportion. Competitors then become
    evolution strategies and forward-gradient methods.
- **Put on hold:** GPU-efficient TKSeq, the ablations in `pctk/final.py`, a literature check.
- **What actually happened:** the user started a new direction (P5) instead.

### P3 — Final PCTK runs (2026-11-23) — DONE

- 4 methods × 5 seeds (0–4), 30 s each, run one at a time. Results in `results/main/`,
  tables in `results/main/summary.md`, figures in `figures/`.
- BP 98.28 ± 0.05, PCTK 97.41 ± 0.13, TKSeq 95.84 ± 0.24, TK 91.99 ± 0.21. All pairwise
  p < 1e-4.

### P2 — Fix the protocol and retune (2026-11-23) — DONE

- **Why:** a review of the first (120 s) tuning found: PCTK overfit (100% train, validation loss
  rising 0.15 → 0.42) because it made ~4,600 passes over the data; small batches made weights
  blow up (keep rate ~48%); GPU warm-up (~2 s) was counted as training time; there was no
  backprop baseline yet.
- **Changes:**
  - `pctk/methods.py`: `wd` (weight penalty in the keep/reject objective; SGD weight decay for BP)
    and `anti` (two-sided ±d trials, ~10% extra cost). Both off by default.
  - `pctk/run.py`: warm-up runs excluded from the timer.
  - `pctk/tune.py`: budget 120 s → 30 s; 32 configs per method; identical grids for TKSeq and PCTK
    (including sigma 0.05/0.1 and full batch 50,000); selection on best validation accuracy.
  - `pctk/analyze.py`: headline is test accuracy at the best-validation checkpoint.
- **Grid widening (stage 2):** TKSeq's and TK's best settings were at grid edges, so grids
  were extended. Nothing changed meaningfully (TK +0.07 pts). TK's best batch (8192) is still
  the largest allowed, left as is because all its settings land at 89–92%.
- **Findings:** the weight penalty did not help any trial-and-keep method; the overfitting was
  fixed by the shorter budget and sigma 0.1. Chosen settings are in `results/tune/<method>/best.json`.

### P1 — Backprop baseline (2026-11-23) — DONE

- Ran BP before retuning. It beat everything on every measure (98.3% val; ~130× less compute
  than PCTK to 95%). From here the claim was narrowed to "fastest gradient-free method tested".

### P0 — First PCTK study (2026-10-21 to 2026-11-23) — SUPERSEDED

- Built TK, TKSeq and PCTK; tuned with a 120 s budget, 16 configs per method. Superseded by P2.
  Those runs are in `results/tune_old_120s/` (gitignored, kept locally only).

---

## Ideas considered and dropped

| Idea | Why dropped / status |
|---|---|
| Hypernetwork that writes the weights of a new model of chosen size ("weight space programming from the start") | The user clarified they wanted no training at all; a hypernetwork still has to be trained. Led to MCN. |
| Diffusion-style: start from random weights and denoise them into a working model | Same reason; would need a trained denoiser over weight space. Not built. |
| PCTK direction A (non-differentiable networks vs straight-through backprop) | Proposed, never run. Still the most promising use of PCTK. |
| PCTK direction B (magnitude-weighted updates) | Proposed, never run. |
| GPU-efficient TKSeq | On hold. Needed before claiming PCTK is faster than TKSeq for any reason other than implementation. |
| Ablations (`ablate_anti`, `ablate_merge`, `ablate_nowd`, `ablate_smallB` in `pctk/final.py`) | Commands exist, **never run**. No results folder for them. |
| Full literature search for PCTK and MCN | Only quick searches done. Needed before any novelty claim. |

---

## Known caveats

Anyone continuing should know these before quoting results:

1. **At equal compute, TKSeq beats PCTK.** From `results/main/summary.md`: FE to 95% is
   6.4e6 for TKSeq vs 2.0e7 for PCTK. PCTK is ahead only in wall-clock, and TKSeq's
   wall-clock is limited by a Python per-neuron loop. (Now also stated in `README.md`.)
2. **PCTK's "gradient-free" is weak here:** it uses everything needed to compute the exact
   gradient, and its cost advantage relies on one hidden layer.
3. **MCN client compute is estimated from operation counts, not measured.**
4. **MCN width table** (`mcn/README.md`, Result 1) came from `mcn/scale.py`, which only prints;
   its raw output is not saved in the repo.
5. **MCN-fed uses default hyperparameters** (`hp = {}` in `mcn/out/fed_mcn_H256.json`), i.e. the
   defaults in `mcn/mcn.py` / `mcn/fed.py`.
6. Wall-clock numbers are from one laptop GPU (RTX 5060 Laptop). FE is the portable measure.

---

## Next steps (prioritised)

1. **Check what the learned graph adds to local features.** Compare a direct patch readout with and without NCN neurons at matched feature scales and widths. [Proposed follow-up](hybrid.md#next-experiment)
2. **Literature check for MCN**, especially DeepAFL and SAFLe (arXiv 2512.03336), before any
   novelty claim.
3. **Raise MCN's accuracy ceiling** (~94% at H=256): add a diversity term to direction choice;
   understand why random directions win at large H.
4. **Halve MCN upload** by sending only the symmetric half of each k×k moment matrix.
5. If PCTK is revisited: run direction A (step/quantised networks vs straight-through
   backprop), with B inside it; write a GPU-batched TKSeq first so the comparison is fair.
6. Save raw output from `mcn/scale.py` to `mcn/out/` so the width table is reproducible from files.

---

## Handover notes: files and commands README.md doesn't cover

**Running MCN scripts:** they write to a relative `out/` folder, so run them from inside `mcn/`
(`cd mcn; python fed.py --part mcn`). Running them from the repo root writes to `./out/`
instead of `mcn/out/`. `docs/experiments.md` shows the correct commands.

**The 14 FedAvg configurations** were three runs (pathological split for all; the first run also
did IID):

```bash
cd mcn
python fed.py --part fedavg > out/fedavg_log.txt 2>&1          # E∈{1,5}, lr∈{0.05,0.1,0.2}, patho+iid
python fed.py --part fedavg --splits patho --tag _ext  --hp '{"E":[5,10],"lr":[0.4,0.8],"B":[50]}'
python fed.py --part fedavg --splits patho --tag _ext2 --hp '{"E":[10,20],"lr":[0.1,0.2],"B":[50]}'
```

**Files not explained elsewhere:**

| Path | What it is |
|---|---|
| `pctk/run.py` | One training run → JSON learning curve. Called by `pctk/tune.py` and `pctk/final.py`. |
| `results/tune/<method>/best.json` | Chosen hyperparameters; `pctk/final.py` reads these. |
| `results/tune_old_120s/` | Superseded 120 s tuning (P0). Gitignored. |
| `mcn/out/fed_mcn_H256.json` | MCN-fed results for central / IID / pathological splits, incl. weight differences. |
| `mcn/out/fed_fedavg_H256*.json`, `fedavg_log.txt` | FedAvg learning curves (see commands above). |
| `mcn/out/sweep_{stein,random}_H256.json` | Validation-only MCN hyperparameter sweeps (`sweep.py`). |
| `mcn/out/local_H256.json` | v1 vs v2 (global vs local moments) comparison (`try_local.py`). |
| `data/mnist_split.pt` | Cached 50k/10k/10k split made by `common.load_mnist()`. Gitignored. |
| `scratch/` | Logs, smoke tests and early untuned runs (`tune_v2*.log`, `final_main.log`, `bp/`, `par.json`, `seq.json`). Gitignored. `scratch/fake/` holds copies of early scratch runs (the same run copied as several "seeds") used only to smoke-test `pctk/analyze.py`. Not real results. |
