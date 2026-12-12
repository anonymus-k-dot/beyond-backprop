# Text NCN

For the 500,000-parameter word generator, start with [English completion and dialogue](chat.md#generate-english-text). The byte-level Shakespeare and authored grammar experiments are described below.

## Conversational NCN

The conversational model supports short English exchanges about names, friends, places of residence and origin, likes, favorites and definitions. It can ask for missing information, take a short answer, recall a previous topic, correct a fact, forget a supported fact or summarize a person's facts. For a supported relationship question such as “Where does my friend live?” it can follow two links in the current session. It also handles greetings and a small set of social exchanges. Names and factual values can contain words outside its fixed output vocabulary.

An authored parser converts each message into an operation and extracts text spans. A separate memory stores facts and tracks the current subject, requested information and recent emotion. The parser supplies features such as a read request and the presence of a matching fact. For a rule requiring $k$ features, the NCN gate receives the integer $k$ minus the number present. Its crossing unit activates exactly when all required features are present. The most specific active rule chooses the response action. Another bank of crossing units predicts the next output symbol from the action's current prefix state. A placeholder copies a bound text span into the response. The compiler uses NCN's inverse to initialize the displacement of each unit. Session updates change memory while network weights stay fixed.

There are 32 action units, 291 decoder units and 124 decoder symbols including placeholders and punctuation. The exported CPU checkpoint occupies 312,311 bytes. Median compilation took 2.16 ms after imports across seven batches of ten builds. No training corpus, pretrained weights, backpropagation or Transformer is involved. The parser and sentence productions supply the linguistic knowledge. Unsupported wording can trigger a clarification or be misparsed. The tests establish behavior on specified dialogue tasks; open-domain conversation quality is unmeasured.

~~~powershell
python -m demos.conversation_ncn chat
python -m demos.conversation_ncn chat --model results/conversation_ncn/model.pt
python -m demos.conversation_ncn chat --say "My friend is Mira." --say "Mira lives in Pune." --say "Where does my friend live?"
python -m unittest -v tests.test_conversation_ncn
~~~

The eight conversation tests cover all policy rules and decoder states, cross-turn corrections, pronouns, reverse and two-link lookups, open-valued facts, unsupported input, separate sessions and checkpoint replay. The interactive command was also exercised through correction, reset and exit. [Dialogue network](../demos/conversation_ncn.py) · [Parser and session memory](../demos/conversation_state.py) · [Tests](../tests/test_conversation_ncn.py)

## Word model with zero training text

The rule-compiled model assigns a probability to each next word in a small English grammar. Its 38 tokens cover pronouns, animal nouns, determiners, modifiers, verbs, places and the period. The language prior is the hand-written lexicon, relative word weights and recurrent state transitions. The builder reads zero text files and fits zero examples. It runs on CPU and can compile in memory on each invocation. [Builder and generator](../demos/rule_ncn.py) · [Exported network](../results/rule_ncn/model.pt)

The prefix parser tracks the phrase phase and subject number. Eleven root neurons encode the phases. For root $i$, a phase code $s$, and target height $H$, its gate is $z=k(s-i)$ with $|k|>H$. The NCN inverse at the matching phase chooses displacement $d=+H$ or $-H$ from the sign of a noise draw. The crossing response $[|d|-|z|]_+$ is exactly $H$ when the phase matches and zero at every other integer phase. Its outgoing word weights encode the default mass vector divided by $H$.

For each phase whose plural distribution differs from its default, the compiler takes their signed mass difference and constructs a child neuron. Its gate vanishes when its parent is active and the saved subject number is plural. The child subtracts singular-verb mass and adds plural-verb mass before normalization. Two phases require this edit. In this construction residuals come from comparing symbolic rules. Changing the random seed can change the internal signs and slopes while preserving the same word distribution. The compiler has no mechanism to acquire new English vocabulary or grammatical rules from noise.

All 19 reachable states matched their specified probability vectors exactly. Tests also checked agreement after each of eight animal subjects and five intervening place nouns. Disabling the correction neurons removed the correct plural verb in all 20 plural cases. These checks measure implementation of the supplied grammar. General-English prediction quality is unmeasured. The saved checkpoint is 8,561 bytes. Median single-build time was 0.74 ms over seven batches of 100 CPU builds, excluding interpreter startup, imports and serialization. [Verification tests](../tests/test_rule_ncn.py)

~~~powershell
python -m demos.rule_ncn generate "The small birds near the river" --seed 0
python -m demos.rule_ncn next "The small bird near the trees"
python -m demos.rule_ncn build --out scratch/my_rule_ncn.pt
python -m demos.rule_ncn generate --model scratch/my_rule_ncn.pt --sentences 3 --seed 8
python -m unittest -v tests.test_rule_ncn
~~~

## Byte model trained on text

Text NCN is a small autoregressive language model. It accepts an eight-byte context, predicts a distribution over all 256 byte values, and samples one byte at a time. It learns the corpus's character frequencies and some spelling patterns. Its sampled continuations are generally incoherent. [Implementation](../demos/text_ncn.py) · [Trained seed-0 model](../results/text_ncn/text_ncn.pt)

## How it learns

Each byte has a frozen 32-dimensional Gaussian embedding. At each position the model multiplies the embedding elementwise by a position-specific Gaussian vector, weights it by the inverse square root of its distance from the prediction, then sums across positions. It standardizes those 32 features using the training contexts and adds an intercept.

The model fits ridge outputs to the one-hot next-byte labels. For each new neuron, the current 256-dimensional prediction residual specifies a hidden response along a random output direction. NCN inverts its crossing activation and solves for incoming weights analytically. Twelve candidates compete in each round. A new neuron can read up to four earlier neurons, and its incoming weights freeze after admission. Leaf removal and the final output fit use the original NCN rules. The construction budget is 32 births, with a per-node cost of 0.00001. All three fitted NCNs retained 32 neurons. [Shared construction equations](NCN.md) · [Text experiment protocol](plan.md#p21--byte-level-text-ncn)

For sampling, the model clips negative ridge scores to zero, normalizes the rest, and mixes in an add-half-smoothed training unigram distribution. An all-zero row uses the unigram distribution. Validation selects the unigram weight from 0.03, 0.1 and 0.3. Each full NCN selected 0.1. The graph, normalization statistics and output distribution fit without backpropagation or pretrained weights.

## Comparison

We split the 1,115,394 corpus bytes in file order, 80%/10%/10%, before building windows. All models received the same 32,768 distinct training targets sampled from the first partition. NCN used 8,192 validation targets for output calibration. The baselines had fixed settings. We scored all 111,532 eligible test targets. A context never crossed a partition boundary. The three neural initialization seeds shared one data split. The deterministic trigram was fitted once. [Original Tiny Shakespeare corpus](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt) · [Per-run results and corpus hash](../results/text_ncn/results.json)

| Model | Test bits/byte ↓ | Byte perplexity ↓ | Top-1 accuracy | Stored scalars, seed 0 | Checkpoint, KiB | Fit, seconds | Peak extra fit memory, MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Text NCN | 4.319 | 19.96 | 22.01% | 27,788 | 243.5 | 1.09 | 341.5 |
| NCN with noise-only incoming weights | 4.306 | 19.78 | 22.36% | 27,788 | 243.5 | 0.99 | 309.5 |
| NCN scaffold with ridge readout | 4.379 | 20.82 | 19.91% | 17,216 | 137.1 | 0.014 | 208.4 |
| Interpolated byte trigram | 3.214 | 9.28 | 36.39% | 15,199 | 64.1 | 0.065 | 2.3 |
| One-layer GRU | 3.221 | 9.33 | 36.14% | 22,976 | 92.3 | 1.84 | 45.3 |
| One-block causal Transformer | 3.217 | 9.30 | 35.80% | 25,440 | 104.9 | 3.22 | 6.0 |

Bits per byte is mean negative base-two log probability of the observed test byte. Perplexity is two raised to that loss within each run. Quality columns give arithmetic means across runs. Fit time is the synchronized median on an RTX 5060 Laptop GPU. Memory is peak additional PyTorch tensor allocation during fitting, above the loaded splits. NCN time includes its validation calibration. Serialized sizes use seed 0 and exclude optimizer state. Stored scalars include NCN's frozen sketch and the trigram's integer keys and counts. NCN uses float64, while GRU and Transformer weights use float32. These runs match labeled targets but have different computation budgets.

The trigram interpolates suffix counts with shorter contexts using the number of distinct observed continuations as backoff mass. The GRU uses a 32-dimensional byte embedding and 32 hidden units. The Transformer uses one width-32 block with two attention heads, learned positions, a causal mask and a width-64 feedforward layer. Both train from scratch with next-byte cross entropy for four passes, batch size 128 and AdamW at 0.003. The model families are established; the table measures these local implementations on this split. [GRU paper](https://arxiv.org/abs/1406.1078) · [Transformer paper](https://arxiv.org/abs/1706.03762) · [Benchmark code](../benchmarks/text_benchmark.py)

Growing the NCN lowered test loss relative to the scaffold in every seed. Keeping the incoming candidate weights at their random initialization gave slightly lower loss than residual-guided synthesis in every seed. The classifier still used residuals for parent selection and admission in this control. These runs establish a working text implementation and a baseline for further experiments. The eight-byte context, single corpus and sampled training targets limit conclusions about longer text.

## Run it

From the repository root, generate with the saved checkpoint or fit a new model on a plain-text file. For prompts shorter than eight bytes, generation pads the initial context on the left with spaces. The command samples raw bytes and displays invalid UTF-8 sequences with replacement characters.

~~~shell
python -m demos.text_ncn generate "To be, or " --bytes 80 --seed 0
python -m demos.text_ncn train data/tinyshakespeare.txt --out scratch/my_text_ncn.pt
python -m demos.text_ncn generate "Speak " --model scratch/my_text_ncn.pt
~~~

To reproduce the comparison, obtain the original corpus and run the benchmark with CUDA-enabled PyTorch. The benchmark verifies the SHA-256 hash before training. The exported NCN reproduced the complete GPU top-1 prediction vector on CPU and agreed on test bits per byte within 1e-9.

~~~shell
curl.exe --create-dirs -fL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o data/tinyshakespeare.txt
python -m benchmarks.text_benchmark --out scratch/text_benchmark
python -m unittest -v tests.test_text_ncn
~~~
