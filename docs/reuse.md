# P46 · Reusing experience in RSI chat

The [continual learner](continual.md) already learned individual corrections. P46 adds shared next-token transitions and a symbolic layer that finds relationships between those corrections. The Event NCN checkpoint stays frozen. The extra graph, local weights and indexes increase the total model size. They use explicit examples and no gradient updates.

## Try an unseen outcome

Run a disposable session so the experiment leaves your personal database alone.

```powershell
python ncn_chat.py --model rsi-chat --state :memory: --show-source
```

Enter each line in order. In this mode closing the session or using `/reset` discards the experiment.

```text
/teach Probe al => Violet.
/teach Tap al => Soft.
/teach Probe bo => Violet.
/teach Tap bo => Soft.
/teach Probe ce => Indigo.
/teach Tap ce => Loud.
/teach Probe es => Violet.
Tap es
/stats
```

The measured reply was `[composed] Soft.` The learner saw the reading for es and had never seen its sound. Two other objects with that reading made the same sound, and a different reading went with a contrasting sound. The engine has no built-in vocabulary for these properties. A test switches the new object's reading between two supported groups and checks that the prediction follows it. A contradictory observation breaks the association. A learned correlation can still be wrong.

## How examples combine

The [chat model](../demos/continual_ncn.py) commits one correction at a time. A shared node represents a two-token history and an outgoing token. Each local path links to those nodes in order, retaining its own NCN displacements. The original decoder can reconstruct its longer contexts for repeated words. Sharing a transition preserves the earlier local weights. It does not prune them. The in-memory indexes rebuild on open and incorporate only new rows during a session.

The [transfer layer](../ncn/reuse.py) tries these sources in order.

1. Exact corrections use the original local learner. New protected prompts keep a snapshot of their fresh-session reply. Both bypass generalization.
2. **Composed** replies use repeated input contexts. Remove punctuation and omit one word at each position in turn. Two examples that differ there can show where the changing word appears in the response. A shared output pattern can then take a new word. Two different input contexts can also share a fact when at least two distinct values produce matching, distinct replies in both contexts and all overlaps agree.
3. A second route to **composed** replies treats one earlier response as a feature for predicting another. Group the overlapping objects by their first response after masking the object's own name. Require consistent outcomes within each group, at least two different outcomes overall and two supports for the queried group. If different predictions compete or a supported context lacks an answer, defer to the frozen generator. No guessed answer becomes a training label.
4. **Pooled** replies use the shared transition graph when distinct nearby personal examples agree on the entire answer. The decoded path must match that consensus. Otherwise the ordinary **continual** local decoder can handle nearby messages outside the supported contexts.
5. **Shared** replies use a separate [short conversation readout](../results/reuse_ncn/readout.json). **Generated** replies come from the frozen Event NCN when the other sources decline. The generator can still give generic or inappropriate replies.

The graph uses normalized word and adjacent-pair features. A center contributes `max(0, 0.52 - cosine_distance)^2` to its outgoing transitions. At least two centers must fire, one with cosine similarity of at least 0.65. Together they must cover every input word. A beam search follows the summed transition weights and penalizes recently repeated replies. These are hand-chosen, domain-independent assumptions. The answers and object associations come from examples. This hybrid uses explicit token alignment and agreement checks alongside NCN neurons.

## The apology loop

The old system answered both messages with apologies. I wrote [109 training pairs](../examples/conversation.jsonl) for short conversational turns. The build rejects both reported prompts even after case and punctuation normalization. Similar prompts and both resulting answers occur in training. The readout has 291 distinct transitions and 988 links. A fresh run gave the following exchange.

```text
You> hello
[shared] Hi! How's your day going?
You> why are you sorry?
[shared] I may have misunderstood you. What did you mean?
```

A nearest-neighbor lookup on the same pairs gave the same two replies. The second response reacts to the user's words without checking whether the last reply was an apology. These examples are development diagnostics. They give no evidence of broad conversational understanding. Requiring word coverage stopped the graph from treating “I am not fine” as good news, but it also rejected “what did you mean by that”. A declined match still receives an Event NCN reply.

## Evaluation after restart

The [benchmark](../benchmarks/reuse_ncn.py) shuffled 138 corrections with seed 46. It assigned made-up identifiers and random attributes. Both NCNs reopened their SQLite files before testing. Exactness uses the existing tokenizer. The nearest-neighbor baseline selects one whole reply by cosine similarity with the same word and pair features as the shared readout.

| Task | Nearest neighbor | P45 | P46 |
|---|---:|---:|---:|
| Recall taught examples | 138/138 | 138/138 | 138/138 |
| Copy new values into learned positions | 0/48 | 0/48 | 48/48 |
| Answer a known fact in another learned phrasing | 0/48 | 0/48 | 48/48 |
| Predict a second outcome from a first observation | 0/48 | 0/48 | 48/48 |

The phrasing task assigns three independent facts to each identifier. The outcome task uses six groups of ten objects, with two observed outcomes per group. Whole-reply retrieval cannot produce an unseen name in its answer. The comparison tests a narrow advantage of composition. The constructed tasks match the learner's single-word assumption and do not establish causation or natural-language reasoning.

Neither online learner activated on 54 unknown identifiers. The nearest-neighbor control always returns an answer. All 160 fresh-session dialogue probes gave identical replies under P45 and P46. This measures drift, not quality. The P45 radius policy had no promotions on this stream. The checkpoint hash stayed unchanged.

The [results](../results/reuse_ncn/results.json) record 712 local displacements sharing 272 nodes. The P46 SQLite file measured 118,784 bytes versus 147,456 for P45. The bundled conversation graph adds 31,234 bytes. The raw nearest-neighbor pairs used only 5,759 bytes of compact JSON. These counts exclude in-memory indexes, Python overhead and the common frozen checkpoint. Storing ordered input tokens and changing serialization also affect the database sizes.

## Persistence and reproduction

New feedback uses version 2 of the local database. The first new write upgrades a version 1 database in the same transaction. Older clients cannot open it afterward. Close other clients and keep a backup if you need to downgrade. Existing corrections remain active. Only old examples whose original token sequences can be recovered and verified against both hashes join the transfer index. Old protected centers keep the P45 behavior. The database contains recoverable personal text.

Use `/stats` to inspect personal examples, supported input contexts, shared nodes, links and local neuron counts. A supported context has at least two distinct fillers without conflicting labels. This count includes contexts that cannot yet predict new values.

```powershell
python -m unittest tests.test_reuse_ncn tests.test_continual_ncn
python -m benchmarks.reuse_ncn --build-only --out scratch/reuse_ncn
python -m benchmarks.reuse_ncn --out scratch/reuse_ncn
```

The final command also needs the original EmpatheticDialogues archive for the 160 probes. To rebuild the bundled readout after editing the conversation data, use `--build-only --out results/reuse_ncn`. Ordinary personal corrections require no rebuild.
