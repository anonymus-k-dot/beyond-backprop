# Continual learning and bounded recursive self-improvement

**P46 update.** The current `rsi-chat` adds [shared transitions and learned relationships](reuse.md). The P45 measurements below describe the original local learner, reproduced with `reuse=False`. Its token losses still govern individual updates. They do not score the additional reply paths.

P45 adds an optional online learner to [Event NCN](events.md). It learns English prompt/reply examples individually, including words outside the base vocabulary. It can reproduce a correction immediately and across restarts. The current evidence supports persistent local learning. It does not establish general reasoning improvements.

## Teach a correction

```powershell
python ncn_chat.py --model rsi-chat --show-source
```

While chatting, enter these lines individually.

```text
I was rejected by the college.
/correct I'm sorry. Are you applying somewhere else?
/teach What is lumora? => Lumora is the name of our reading club.
/protect I got the job.
/stats
/reset
What is lumora?
/quit
```

- `/correct` teaches the last user message in the current session. It requires a desired answer. The model never treats its own output as a label.
- `/teach` adds a pair directly. Feedback applies to the message alone, independent of earlier conversation. The English tokenizer normalizes capitalization, retains limited punctuation and accepts 1–64 tokens per side. Check the result before relying on precise names or numbers.
- `/protect` saves the fresh-session answer for a new prompt. An identical example is a no-op. A different target for a previously taught or protected prompt is rejected. Use a separate state for conflicting experiments.
- `/stats` reports protected prompts, neuron count and policy decisions. The policy's observation count is the current unfinished challenge window. Ordinary chat never updates it.
- `/reset` forgets the current conversation, including the prompt available to `/correct`. It keeps the learned network. The source label `continual` indicates an active correction and `generated` indicates fallback to Event NCN.

The default database is `data/continual_ncn.sqlite`, ignored by Git. Prompt features and token transitions can reveal the original examples. Treat the file as private, unencrypted training data. Back it up with the chat closed. Use a new `--state` path for a fresh learner. To bypass all corrections, use `--model event-chat`.

## Add a stream of new data

The [sample stream](../examples/continual.jsonl) has four labeled examples. Each line is a JSON object with string fields `prompt` and `reply`.

```powershell
python -m demos.continual_ncn --state scratch/club.sqlite --learn examples/continual.jsonl
python ncn_chat.py --model rsi-chat --state scratch/club.sqlite --say "What is lumora?"
```

The second process responded “Lumora is the name of our reading club.” In the sample run the four updates added 35 crossing units. Use `--learn -` to process a UTF-8 JSONL stream from standard input. The trainer commits each example before reading the next and prints a record of the update. If a line fails, prior commits survive. Correct the bad line and replay the file. Previously committed duplicates do not grow more units. The trainer needs only the frozen checkpoint and the new data.

## What changes during an update

The [learner](../demos/continual_ncn.py) reads the frozen 500,000-scalar checkpoint and adds a variable-size SQLite layer. The database records the base checkpoint hash, input centers, output transitions, neuron displacements and growth policy. The total model grows beyond 500,000 parameters. A database from a different checkpoint, schema or policy is rejected.

1. Represent the prompt with normalized, frequency-weighted words, lemma features and adjacent pairs. Compute the current model's probability of each given reply token using the earlier correct tokens. Include the end marker.
2. Choose a suffix length sufficient to disambiguate repeated phrases. For a target of probability `p` below 0.97, the required displacement at the new center is `h = (0.97 - p) / (1 - p)`. Skip positions already at or above the threshold. The [NCN construction](../ncn/continual.py) uses the crossing preimage and checks the requested activation. Existing units are left intact.
3. For a matching suffix, a unit's activation is `a = max(0, h - distance/radius)` where distance is one minus cosine similarity to the prompt center. Combine the current distribution with the target unit vector using `P' = (1 - a) P + a one_hot(target)`. Mismatched suffixes have zero activation. The model can emit a new word even if its frozen probability was zero.
4. Cap the radius by the distance to the closest earlier teaching or protection center. Because every displacement is below one, the new unit has exactly zero influence there. A collision of distinct prompts in feature space rejects the update. The admission check requires the requested confidence at every target and no increase in the new example's loss. Neither fitting nor the guard requires backpropagation, gradient descent, revisiting historical reply targets or rebuilding the base network.
5. During local inference the new units modify next-token probabilities and decode greedily. Equally close active centers with incompatible labels cancel the ambiguous prefix of the update sequence. A later, closer correction can resolve it. If neither local inference nor the P46 transfer paths supply an answer, the original Event NCN beam search runs.

The radius bound protects **specific input centers**. It cannot guarantee identical behavior on every unregistered input or after changes to conversation history. Nearby unrelated messages may still activate a correction. Memory grows with the data. The current implementation scans stored centers on each update and query. It is suited to small local streams, and scaling remains open.

## What RSI changes

Here RSI means bounded recursive self-improvement of the rule used to grow new neurons. It does not rewrite code. The initial policy proposes a radius of 0.24. It generates two alternatives by dividing or multiplying its current radius by 1.6 within [0.04, 0.70].

On a new labeled message, the learner scores three hypothetical widths on the **previous network** before that message is committed. It keeps all earlier clearance constraints and output displacements fixed. When eight examples with different candidate scores have arrived, it selects a challenger only if its average loss beats the incumbent by more than 0.01 bits per token. The winner sets future widths and generates the next pair of challengers. Deployed old radii never change. A decision and its scores are stored with the transaction. The comparison estimates the effect of changing width without replaying three alternative training histories. It optimizes one parameter and requires external feedback.

## Measurements

The [benchmark](../benchmarks/continual_ncn.py) creates disposable databases, checks the P44 checkpoint hash before and after, reloads each database and compares against a fixed-radius version. The [recorded results](../results/continual_ncn/results.json) contain every policy decision. Run the following commands with the original EmpatheticDialogues archive for the benchmark. Unit tests require no training archive.

```powershell
python -m unittest tests.test_continual_ncn
python -m benchmarks.continual_ncn
```

The natural stream contains 768 distinct eligible conversation starters from the existing validation partition, introduced in three blocks of 256. This partition was used for earlier model calibration. Each incoming human reply was scored before learning. Scores average the per-turn mean bits over tokens, using a probability floor of 1e-12 for unseen words. These numbers are specific to the online decoder and differ from P44's aggregate benchmark.

| Measure | Frozen | Fixed growth | Adaptive growth |
|---|---:|---:|---:|
| Natural stream, bits before each update | 5.5326 | 5.5340 | 5.5338 |
| Tokenized teaching replies recalled after restart | — | 768/768 | 768/768 |
| Additional neurons | 0 | 9,692 | 9,692 |
| Database size in bytes | 0 | 2,584,576 | 2,617,344 |
| Controlled exhibit stream, bits before each update | 20.815 | 11.913 | 11.043 |
| Unseen exhibit phrasings, exact answers | 0/48 | 48/48 | 48/48 |
| Unseen exhibit phrasings, bits per token | 20.827 | 1.135 | 0.626 |

All previously taught prompts retained identical measured loss at the block boundaries. The 32 locked and 128 unlocked test starters preserved their original fresh-session replies after each experiment. The adaptive policy narrowed to 0.15 on natural dialogue. It barely changed prediction quality and did not beat the frozen model on new natural examples.

The controlled stream assigns 48 fictional exhibits to randomized galleries, teaches two phrasings per exhibit and holds out a third. The adaptive radius grew through three promotions to 0.70. Probability assignment improved, but both growth methods answered all 48 held-out phrasings correctly. These are close lexical variants. An initial manual test surfaced an invented gallery assignment for an unknown exhibit. After adding the tie guard, neither learner activated on 48 fresh names or three ambiguous controls. This is a development check.

Exact recall is a memory test. The suffix units can encode an entire response, and a simple key-value or nearest-neighbor store may compete on this benchmark. The next comparison should measure transferable improvements on independently written paraphrases, contradictions and new topics per byte of persistent state.
