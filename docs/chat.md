# Chat and language examples

Run the commands from the repository root. See the [research paper](NCN_PAPER.md) for the distinction between learned models, authored programs and noise controls.

## Generate English text

Use the **speaker** model to finish a sentence or the **listener** model to reply to a message. Each has 500,000 frozen neural scalars. They are separate checkpoints and the two tasks run independently. Both work offline after installing the repository dependencies. Inference needs neither the training archive nor a GPU.

```powershell
python -m demos.word_generation "I went to the park"
python -m demos.word_generation "Yesterday I" --sentences 2 --seed 7 --temperature 0.7 --max-tokens 30
python ncn_chat.py --model text
```

The generator preserves the input prefix. With the included [speaker checkpoint](../results/word_completion/model.pt) and default seed, the first example completed as “I went to the park and read a book.” Another run completed “I felt nervous about” with “going back to school.” Outputs vary with the seed. Temperature controls search randomness, with zero selecting deterministically. The limit counts new words and punctuation. Use 1–8 sentences and 5–128 new tokens, allowing at least five per sentence. Search stops after at most 32 tokens per sentence.

This small English word model works best on short personal experiences. It can mix tenses, invent details, lose track of a subject or produce an awkward fragment. Punctuation alone does not establish coherence. Each prefix in interactive text mode starts a new generation.

## Shared model chat

```powershell
python ncn_chat.py --show-source
python ncn_chat.py --say "I have a job interview tomorrow." --say "I got the job!"
python ncn_chat.py --model learned-chat --show-source --say "My name is Ali." --say "What is my name?"
```

The CLI opens `ncn-chat`. Use `/use text` for sentence completion, `/use ncn-chat` to return, `/reset` to clear the active session and `/quit` to exit. The older `/use learned-chat` route includes authored handling of names, locations, preferences, corrections and greetings. Only that route uses the session parser in these examples. The flag `--show-source` labels generated replies and session operations. The Python `Interface()` constructor retains its weather default for compatibility.

### Continuous learning

Use `/use rsi-chat` for the persistent [continual NCN](continual.md). Enter `/correct desired reply` after a message or `/teach message => desired reply` to teach an example directly. Use `/protect message` to preserve its current behavior and `/stats` to inspect growth. Resetting clears conversation context only. The other chat models keep their original weights and do not read the corrections.

The [reuse experiment](reuse.md) runs automatically in `rsi-chat`. Use `--show-source` to distinguish transfer across experiences (`composed`), agreement across personal examples (`pooled`), short conversational replies (`shared`), corrections (`continual`), protected snapshots (`protected`) and the original Event NCN (`generated`).

### Predicting event consequences

Run `python ncn_chat.py --model event-chat` or type `/use event-chat`. This experimental listener adds two predictions to P43, one for likely effects and one for reactions. Both influence the generated answer. To inspect the predictions independently, run `python -m demos.event_ncn "My team won the game." --compare "My team lost the game."`. See [training, comparisons and failure cases](events.md).

### Context and outcomes

Run the experimental 500,000-scalar model with `python ncn_chat.py --model context-chat` or type `/use context-chat` during a session. Use `/reset` to forget earlier turns. The default remains `ncn-chat`.

The [P43 trainer](../benchmarks/train_context.py) uses the same 36,629 training turns as P42. It uses the dataset's 32 emotion categories as extra supervision. The [chatbot](../demos/context_ncn.py) sees only conversation text. It receives neither the category nor the dataset's situation description at inference. It has no hand-written sentiment or tense preferences. It shares the earlier decoder's punctuation, question, repetition and beam search rules.

- The [checkpoint](../results/context_ncn/model.pt) keeps 8,192 token priors, 150,000 local word transitions and 71,904 direct message connections. A further 16,000 crossing units associate user words and word pairs with emotion categories. Another 8,000 raise or lower the likelihood of reply words given the inferred category. Each unit stores two scalars. Vocabulary, categories, sparse destinations and calibration settings are extra state.
- The new units use smoothed log ratios from counts. The trainer selects strong associations and writes displacements via the NCN preimage. This is a closed-form construction without backpropagation. The experiment does not establish an advantage over implementing the same mappings with tables.
- At runtime the model combines evidence from the current message and up to three earlier user messages, each limited to 64 tokens. Evidence decays by 0.7 per turn. The model normalizes the category scores, averages their signed effects on reply words and scales that contribution by 0.5. Direct topical cues use the strongest decayed value for each word. The previous assistant reply supplies separate cues. The [validation grid](../results/context_ncn/training.json) selected decay and category strength.

#### What improved

The [evaluation](../benchmarks/evaluate_context.py) uses the previously examined test split. Lower bits per token means higher probability for the real next word, given the real preceding reply words. These scores precede generation and any authored steering.

| Configuration | All 5,242 replies | 2,702 replies with user history | 174 replies with two or more earlier user turns |
|---|---:|---:|---:|
| P42 | 5.823 | 6.150 | 6.429 |
| P43 without the emotion layer | 5.815 | 6.135 | 6.406 |
| P43 without earlier user messages | 5.807 | 6.139 | 6.411 |
| P43 with exchanged user histories of the same length | 5.821 | 6.165 | 6.436 |
| P43 with one earlier user message | 5.798 | 6.122 | 6.408 |
| P43 with up to three earlier user messages | **5.798** | **6.121** | **6.394** |

Earlier user turns raised exact emotion classification on later turns from 19.5% to 35.2%. This is limited short-term context. Only 40 test replies had three prior user turns.

For a harder matching check, we formed 778 disjoint pairs of conversation starters with differing labels and overlapping vocabulary. We matched greedily by decreasing binary TF-IDF cosine similarity, requiring at least 0.25. We compared the joint likelihood of each pair of real replies against the swapped assignment. Ties count half. P43 scored **76.7%**, compared with **73.3%** for P42 and **73.1%** for P43 with its intermediate layer disabled. Word overlap is an imperfect proxy for shared subject matter.

#### Where it still fails

On [16 manually written outcome pairs](../benchmarks/context_probes.py) both P42 and P43 assigned 12 pairs correctly. P43 without the emotion layer got 13. With each outcome moved to the previous user turn, the current input fixed to “It happened yesterday.” and no intervening listener text, P43 got 13 correct while P42 tied on all 16. Direct history cues alone also got 13. The extra layer has yet to show a gain on this small challenge.

P43 produced different text on 12 of 16 direct pairs and 11 of 16 history-only pairs. A different answer can still be inappropriate. The model congratulated the speaker after “I got the job.” but asked “What kind of job is it?” after “I lost the job.” It congratulated a parent for both graduation and expulsion. See [all generated examples and scores](../results/context_ncn/results.json). There was no independent human rating.

Rebuild with the original EmpatheticDialogues archive mentioned below. The evaluator also needs the bundled P42 baseline.

```powershell
python -m benchmarks.train_context
python -m benchmarks.evaluate_context --model scratch/context_ncn/model.pt
python -m unittest tests.test_context_ncn
```

### Reply model

The [new listener](../demos/reply_ncn.py) starts a fresh answer on each turn. In a local run the two job messages above produced “I hope you get the job!” and “Congratulations! What kind of job is it?” On a fresh session “I just got a new puppy!” produced “What kind of puppy did you get?” The model also misses direct questions. It answered “What is your name?” with “I can relate to that.”

The [trainer](../benchmarks/train_reply.py) uses 36,629 listener turns from the EmpatheticDialogues training split. It learns two kinds of sparse connections without gradients.

1. **Word order.** A distribution over 8,192 tokens supplies the starting probabilities. Another 150,000 crossing units capture transitions after the last one, two or three listener tokens, with shorter histories taking over for rare sequences. Each reply begins with three start markers.
2. **Message context.** For each response word the initial residual is its presence in a training reply minus its average presence. The trainer scores how well individual user words, adjacent pairs and earlier listener words predict positive residuals. It selects 95,904 connections by regularized squared-error reduction scaled by word frequency. It solves a joint scale per output word to account for cues firing together, then writes the resulting lifts into crossing units using the NCN preimage. These residuals measure word presence across a turn, independently of next-token error.

The [checkpoint](../results/reply_ncn/model.pt) holds 8,192 priors plus a center and displacement for each of 245,904 units, totaling **500,000 frozen scalars**. The vocabulary, integer destinations and validation-selected strength of 0.75 are additional state. At each step the model multiplies the local distribution by `(1 + summed lift)^0.75` and normalizes. Sparse lookup evaluates only matching integer centers, where the crossing equals the absolute displacement. This is a sparse word model with a closed-form residual fit. The experiment does not isolate an advantage of the crossing activation over a lookup table.

The context contains up to 64 current user tokens and 16 tokens from the previous assistant turn. The last four generated replies are kept for repetition checks. There is no transcript search, stored response bank or persistent fact memory. The decoder uses beam search, punctuation and repetition constraints, an optional one-word exclamation and hand-written word preferences for tone and tense. Use `ReplyChat(steer=False)` from `demos.reply_ncn` to disable the tone and tense rules. Both modes generate from the same weights.

#### What the tests measure

The [single-pass fit](../results/reply_ncn/results.json) beat a [four-round fit](../results/reply_ncn/four_rounds.json) at the same size. Validation loss was 5.792 versus 5.805 bits per token. The four-round fit reduced training squared error more. Updating residuals after each batch did not improve generalization here.

| Model | Correct context | No context | Swapped context | Correct pair assignments |
|---|---:|---:|---:|---:|
| One round | 5.823 | 5.911 | 5.965 | 2,256 / 2,621 |
| Four rounds | 5.838 | 5.911 | 5.979 | 2,191 / 2,621 |

The first three columns report bits per token over 78,835 targets in 5,242 test turns. Lower is better. Both versions received the real preceding reply tokens. We exchanged complete contexts between halves of the split and compared the total log probability of the two real replies under each assignment. The **86.1%** single-pass result measures context matching before decoding. It gives no percentage of appropriate generated answers. Randomly paired contexts often differ in subject, making this easier than distinguishing good and bad news on the same topic.

The [generation check](../results/reply_ncn/generation.json) used the first 64 test conversation starters with fresh sessions and deterministic decoding. The default produced 53 distinct replies, including 25 exact tokenized training turns. Disabling word preferences gave 54 distinct and 24 exact matches. In both modes every reply changed when prompts rotated by one, none began with the complete user message and none repeated a word pair. Exact matching misses partial copies. These are development comparisons on previously examined splits. Relevance and tone still need independent human evaluation.

To rebuild, place the original archive at `data/empatheticdialogues.tar.gz` using the download command below. These commands write separate results and generated examples in scratch.

```powershell
python -m benchmarks.train_reply
python -m benchmarks.train_reply --rounds 4 --out scratch/reply_four
python -m benchmarks.evaluate_reply --model scratch/reply_ncn/model.pt
python -m unittest tests.test_reply_ncn
```

### Training and evaluation

The [speaker trainer](../benchmarks/train_completion.py) fits the same sparse word architecture on 36,629 speaker turns from the EmpatheticDialogues training partition. It reuses the listener vocabulary, and context comes only from the preceding listener turn if one exists. The reply following the target is excluded. Training uses clustering, counts and analytical crossing displacements without backpropagation. Each checkpoint also stores the vocabulary, sparse integer destinations and the validation-selected smoothing setting. No external text index is used at generation time.

The [decoder](../demos/word_generation.py) evaluates several suffixes together, scores sentence endings, blocks repeated word pairs, and uses authored lexical and punctuation heuristics. It uses the learned word distributions to choose content. In completion mode the supplied prefix provides both local history and topical cues. It can reuse common phrases from training.

On 116,500 test speaker targets, the [teacher-forced comparison](../results/word_completion/results.json) gave **6.603 bits/token** for the speaker model and **7.578** for the listener. Both received identical vocabulary, ground-truth preceding words and prior listener turns, with the same topic-based scoring method and no lexical tilt. These numbers measure a different task from listener reply prediction below.

The [generation check](../results/word_completion/generation.json) used 64 test conversation starters. For completion it supplied only the first four tokens of each starter. The two chat decoders received the entire starter, with session rules disabled. Each chat turn used its own seed, while completion used seed zero. Times are single-machine medians after model load.

| Mode | Distinct | Final punctuation | Repeated word pair | Exact training turn | Median latency |
|---|---:|---:|---:|---:|---:|
| Original listener sampler | 64 | 62 | 1 | 5 | 93 ms |
| Listener beam search | 47 | 64 | 0 | 41 | 48 ms |
| Speaker completion | 63 | 64 | 0 | 0 | 80 ms |

The listener's shorter answers are often generic or unrelated. Many common replies match complete training turns. The exact-match check uses tokenized whole turns, including the provided prefix for completion. It cannot detect partial copying. These are development checks on a previously inspected split. No human relevance rating was performed.

To reproduce, place the original archive at `data/empatheticdialogues.tar.gz` using the download command below. The trainer writes a separate checkpoint in scratch. The benchmark evaluates the bundled checkpoints and saves aggregate counts and local samples in scratch.

```powershell
python -m benchmarks.train_completion --out scratch/word_completion
python -m demos.word_generation "Yesterday I" --model scratch/word_completion/model.pt
python -m benchmarks.word_generation --out scratch/word_check
python -m unittest tests.test_learned_chat_ncn tests.test_word_generation
```

### Testing the 500,000-parameter chat models

Run `python ncn_chat.py --model noise-chat` for the character-level, weight-scripted English model. Start with “My name is Mira”, “I like restoring old radios”, then “What do you remember about me?” Try “What should I cook tonight?” followed by “Rice and eggs.” Type `/reset` to clear session memory. The shared interface also offers `--model learned-chat` for example-trained replies and `--model transformer` for the earlier word-level authored program.

The English writer starts with the seeded noise-chat network and rewrites its six matrices. It preserves a random gate orientation for each occupied cell. An authored English program supplies the vocabulary, phrases and dialogue rules. Each active crossing cell predicts two printable characters or copy instructions, plus a continuation address. Some cells also encode a memory write or a branch. The checkpoint contains 500,000 frozen scalars, 496 occupied crossing cells and a list of input cues. At run time, Python matches cues, keeps session variables and interprets copy instructions. The weights select the matching program and emit its characters. This gives the model scripted conversational skills within the covered topics. Rebuild offline with `python -m demos.noise_chat_ncn`. [Compiler and decoder](../demos/noise_chat_ncn.py) · [English weights](../results/noise_chat_ncn/english.pt) · [Tests](../tests/test_noise_chat_ncn.py)

The noise-only control instantiates the same 250-wide, 500-cell crossing Transformer as the authored model. It draws all six matrices from seeded Gaussian noise and reads and writes printable characters. Its constructor receives only a seed and device. The evaluation compares the model's likelihood for the correct assignment of two replies to two prompts against the swapped assignment. Across 32 seeds and eight fixed prompt pairs it chose the correct assignment 48.44% of the time (chance 50%). Its mean loss was 7.225 bits per character against 6.570 for uniform guesses, averaging equally over the test replies. This small experiment tests random initialization in this architecture. Reproduce with `python -m benchmarks.evaluate_noise_chat`. [Noise-only results](../results/noise_chat_ncn/results.json)

The example-trained model uses 36,629 listener turns from EmpatheticDialogues. Its 500,000 frozen scalars comprise 1,024 attention coefficients, 16,384 word priors and salience values, 196,608 word-to-topic scores and two coefficients for each of 142,992 crossing units. The checkpoint also stores the vocabulary, sparse connection destinations and smoothing setting. Four fixed attention heads read three previous reply words and a topic ID. Word associations between speakers give extra probability to continuations related to the prompt. Training uses counts, clustering and analytical weight writes. The original sampler, available as `LearnedChat(legacy=True)`, ranks 16 candidate replies. The previous assistant turn supplies limited context. [Dataset and authors](https://github.com/facebookresearch/EmpatheticDialogues) · [Implementation](../demos/learned_chat_ncn.py)

On 78,835 test token targets, loss was 5.875 bits per token with the correct prompt, 5.939 with prompt information disabled and 5.955 with context rotated across turns. A reply unigram scored 8.092. These scores measure next-token probabilities before sampling and reranking. On 64 first-turn test prompts, all 64 outputs were distinct and seven matched a complete training reply after tokenization. The model sometimes asks a relevant follow-up and sometimes gives an unrelated or unfinished reply. The test split was inspected during development. [Checkpoint](../results/learned_chat_ncn/model.pt) · [Results and example replies](../results/learned_chat_ncn/results.json)

To reproduce the learned model with the authors' archive:

~~~powershell
curl.exe --create-dirs -fL https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz -o data/empatheticdialogues.tar.gz
python -m demos.learned_chat_ncn --out scratch/learned_chat_rebuild
~~~

### NCN-written chat Transformer

Launch `python ncn_chat.py --model transformer` or type `/use transformer` in a running session. Try “How's it going?”, “I play piano with my sister”, “I read books on Sundays” and “What did I say about music?” The model also handles supported personal facts, corrections and definitions through the session dialogue parser. Use `/reset` to clear memory.

The CPU checkpoint contains six frozen float32 parameter matrices: four 250×250 attention projections, a 250×500 crossing-unit gate and a 500×250 emission readout. Their total is **500,000 scalar parameters**, of which **2,555 are nonzero**. The compiler writes them from an authored program, without training, a corpus or pretrained parameters. The model applies one residual causal self-attention block and one residual NCN feed-forward layer. At integer address $j$, exactly one crossing neuron peaks. The analytical inverse at zero supplies its unit emission amplitude. Its readout emits an English symbol and the continuation address fed into the following step.

The parser proposes eligible dialogue actions and binds variable text. Attention selects among the offers. For quoted recall, a 32-bit topic signature in the attention query matches keys for up to 16 earlier topic-tagged messages, and the selected value addresses a span to copy. This bounded memory uses hashed keys and can suffer collisions. The decoder supports 60 authored actions, 215 symbols including copy placeholders, and 500 occupied emission cells. It follows constrained English response paths and can copy previously unseen text. General open-domain dialogue quality has not been established. Widening the matrices alone would not add knowledge.

Rebuild with `python -m demos.transformer_chat_ncn`. Tests check the exact frozen parameter count, checkpoint replay, every compiled emission state, causal masking, disabling attention, topic-key ablation, chat recall and reset. [Compiler and model](../demos/transformer_chat_ncn.py) · [Checkpoint](../results/transformer_chat_ncn/model.pt) · [Tests](../tests/test_transformer_chat_ncn.py)

Run `python ncn_chat.py --model weather` from the repository root, or pass the full path to that script from any directory. Type `/models`, `/use dictionary`, or `/use conversation` to explore the shared interface. Switching preserves each model's in-memory session until reset or exit. Future models can register a constructor and a description in `ncn_chat.MODELS`. An adapter implements `reply(message)` and optionally `close()`.

For weather, enter `forecast 20 22 C` (one hour ago, now, same location) or type `forecast` for guided input. The model estimates 23 °C one hour from now. The assumed rule is $T_{next}=1.5T_{now}-0.5T_{previous}$, with zero intercept. On absolute-temperature inputs, two NCN crossing units compute the positive and negative parts of the hourly change; their signed difference recovers the change exactly. The readout adds half that change to the current reading. Celsius and Fahrenheit produce equivalent forecasts. The coefficients come from this assumption, with no fitted examples. Weather accuracy has not been measured. The two readings are inputs at prediction time. Regenerate the checkpoint with `python -m demos.weather_ncn`. [Model](../demos/weather_ncn.py) · [Weights](../results/weather_ncn/model.pt) · [Interface](../ncn_chat.py)

## Dictionary NCN with 500,000 fixed weights

Run `python -m demos.dictionary_ncn chat` for an offline English dictionary with session memory. Ask “What does bank mean as a verb?”, type `more` for further senses, or run `python -m demos.dictionary_ncn define "ice cream"` for a one-off lookup. The model covers all 147,306 canonical WordNet headwords and phrases and 117,659 distinct gloss records. Its source knowledge comes from direct compilation of Princeton WordNet 3.0. No training or Transformer is involved. [Implementation](../demos/dictionary_ncn.py) · [Compiled dictionary](../results/dictionary_ncn/dictionary.sqlite) · [License](../results/dictionary_ncn/LICENSE-WordNet.txt)

The chat network contributes 37,530 fixed weights. The dictionary contributes 231,235 crossing neurons with two float32 coefficients each. A string index selects a block of up to 32 keys. Each neuron stores a center and a signed displacement chosen by NCN's analytical inverse. At its center the unit emits its gloss ID. On other keys the gate exceeds the displacement, so the unit emits zero. The positive outputs select definition strings in source order. Strings, index entries, code, and the shared gate-scale constant are outside the weight count. Dictionary coefficients encode addresses, so the count measures storage in the compiled network. It does not measure learned linguistic capacity.

The remaining dictionary routes cover 3,899 additional exception forms and 2,931 direct part-of-speech queries. Other part-of-speech requests filter the full sense list. The packaged database occupies 16,470,016 bytes. An exhaustive replay reproduced every canonical headword's source sense IDs in order, and every stored gloss matched the archive. Warm median lookup time was 0.42 ms across 600 CPU queries cycling through six terms, excluding Python startup and terminal output. This is a retrieval measurement; a conventional indexed dictionary may also solve this task efficiently.

To rebuild with the pinned [NLTK distribution of WordNet](https://github.com/nltk/nltk_data/blob/gh-pages/packages/corpora/wordnet.zip), download the reference archive and invoke the compiler. Its SHA-256 is checked before compilation. The database includes the WordNet license.

~~~powershell
curl.exe --create-dirs -fL https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip -o data/wordnet.zip
python -m demos.dictionary_ncn build
python -m unittest -v tests.test_dictionary_ncn
~~~

## Chat with the conversational NCN

Run `python -m demos.conversation_ncn chat` from the repository root. Try telling it “My friend is Mira” and “Mira lives in Pune,” then ask “Where does my friend live?” You can correct the answer with “Actually, Jaipur.” Memory lasts for the current session. Use `/reset` to start over or `/quit` to exit. The CPU model uses authored English patterns, 323 NCN crossing units and variable text copied from the conversation. It requires zero training examples and uses no Transformer. [Implementation](../demos/conversation_ncn.py) · [Compiled network](../results/conversation_ncn/model.pt) · [Design and evaluation](TEXT_NCN.md#conversational-ncn)

### Word-level NCN with zero training text

This model compiles an explicit 38-token English grammar into 13 NCN crossing units. It generates short sentences and returns next-word probabilities without a corpus, a training loop or pretrained weights. The grammar supplies its language knowledge. Compilation took about 0.74 ms on CPU after Python and PyTorch startup. [Implementation](../demos/rule_ncn.py) · [Compiled network](../results/rule_ncn/model.pt) · [Construction and checks](TEXT_NCN.md#word-model-with-zero-training-text)

~~~powershell
python -m demos.rule_ncn generate "The small birds near the river" --seed 0
python -m demos.rule_ncn next "The small birds near the river"
~~~

### Text NCN on Tiny Shakespeare

Text NCN predicts the next byte from the previous eight. It grows a graph of crossing neurons from noise and next-byte errors using the same analytical construction algorithm as the image NCN. The checkpoint can continue a prompt on CPU. Across three initializations it scored 4.319 bits per byte on unseen text. The small GRU scored 3.221, the one-block Transformer 3.217, and the interpolated trigram 3.214. Lower is better. [Text benchmark and reproduction](TEXT_NCN.md) · [Trained model](../results/text_ncn/text_ncn.pt)

~~~shell
python -m demos.text_ncn generate "To be, or " --bytes 80 --seed 0
~~~
