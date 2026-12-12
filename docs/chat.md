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
python ncn_chat.py --show-source --say "My name is Ali." --say "I have a job interview tomorrow." --say "What is my name?"
```

The CLI opens the learned listener. Type `/use text` for sentence completion, `/use learned-chat` to return, `/reset` to clear the active session, and `/quit` to exit. `--show-source` labels neural replies as `generated` and authored operations as `session`. Explicit names, locations, preferences, corrections and greetings use the existing dialogue parser and session-local facts. Facts disappear on reset or exit. The network's weights do not change during a conversation. The Python `Interface()` constructor retains its weather default for compatibility.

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
