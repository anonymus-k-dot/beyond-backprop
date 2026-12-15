# Learning without backpropagation

Can a network turn its prediction errors directly into the weights of a new neuron? A **Neural Crystallization Network (NCN)** grows one feature at a time. It proposes features from training errors, scores how much each would improve a ridge classifier, and can remove features that stop helping.

The strongest NCN in the [final image comparison](docs/RESULTS.md#did-recursion-improve-the-prototype) used **flat residual-weighted prototypes**. It averaged **74.27%** over MNIST and Fashion-MNIST at 80 and 640 labels. Adding parent connections scored 73.36%. The original inverse-based NCN scored 61.40%. The prototype uses a different construction rule, so its improvement leaves the value of the original inverse open.

[Research manuscript covering PCTK, MCN, patch classifiers and NCN](docs/LEARNING_WITHOUT_BACKPROP.md) · [Original NCN paper](docs/NCN_PAPER.md) · [Results and limitations](docs/RESULTS.md) · [Experiment log](docs/plan.md)

The [paired patch analysis](docs/LEARNING_WITHOUT_BACKPROP.md#9-why-the-comparison-with-ridge-changes-the-conclusion) follows the same 24 training pools from 80 to 640 labels. Patch NCN beat shuffled requests in 42 of 48 comparisons. Direct ridge beat patch NCN in 46 of 48, and its relative accuracy improved in every pool as the budget grew. Run `python -m benchmarks.paper_analysis` to check the archived counts and split hashes offline.

**Latest experiments** — [P37–P40](docs/hybrid.md) separate neuron growth from classification, test two new NCN models and add KMNIST character recognition. The joint pixel and prototype model improved on the budget rule across all three datasets on average. It failed the shuffled-request check on two. Independent patches remain the strongest overall comparison in that study.

**Low-label update** — In a [separate comparison](docs/next.md), disabling the random input features at 80 labels improved mean accuracy from **68.01% to 70.35%**. At 640 labels the same policy retains the full model and its **80.71%** accuracy. Compare methods within each study because the partitions differ.

## Quick start

### Teach NCN as you go

Run `python ncn_chat.py --model rsi-chat --show-source` after installing the dependencies. Type the following lines in chat.

```text
hello
/teach My callsign is lina. => Welcome aboard, lina!
/teach My callsign is omar. => Welcome aboard, omar!
/reset
My callsign is nova.
/stats
```

With a fresh state, the last message should produce `[composed] Welcome aboard, nova!` The two corrections establish which word changes in the reply. P46 also uses past observations to predict a new outcome for objects that share a learned property. [Try the experiment and see what transferred](docs/reuse.md).

Each correction grows local next-token neurons alongside the frozen Event NCN. Only explicit feedback teaches it. The learner keeps its state in `data/continual_ncn.sqlite` across restarts. Use `--state` to separate experiments. The adaptive policy changes how far future corrections generalize. [Usage, retention tests and limits of recursive self-improvement](docs/continual.md)

### Chat with the offline NCN

Run the [500,000-parameter listener](results/reply_ncn/model.pt) after installing the dependencies. The model uses your message to predict a new reply one word at a time. It works best on short personal experiences and can misunderstand questions or miss the tone.

```powershell
python ncn_chat.py
python ncn_chat.py --say "I have a job interview tomorrow." --say "I got the job!"
```

The second command produced “I hope you get the job!” followed by “Congratulations! What kind of job is it?” Use `/reset` to clear recent replies. See [how the listener was trained and tested](docs/chat.md#reply-model).

Try `python ncn_chat.py --model context-chat` for the [experimental listener](docs/chat.md#context-and-outcomes). It uses up to three earlier user messages and infers emotion without hand-written tone rules. It improved reply prediction but still confuses opposite outcomes on the same subject.

[Event NCN](docs/events.md) also predicts words associated with likely consequences and reactions. Try a conversation or compare what changes between two events. The experimental model uses no scripted event responses.

```powershell
python ncn_chat.py --model event-chat
python -m demos.event_ncn "I bought a new car." --compare "I crashed my new car."
```

### Generate English text offline

With the dependencies installed, run the 500,000-parameter speaker model from the repository root. The [checkpoint](results/word_completion/model.pt) is included.

```powershell
python -m demos.word_generation "I went to the park"
python ncn_chat.py --model text
```

The first command produced “I went to the park and read a book.” The second opens a prompt for repeated completions. For dialogue, run `python ncn_chat.py`. Type `/use text` to switch to completion or `/use weather` for the previous CLI default. See [examples, training and limitations](docs/chat.md#generate-english-text).

### Check the image experiments

From the repository root, check the P32 graph comparison and P36 input-strength decision with Python alone.

```powershell
python verify_ncn_results.py
python -m benchmarks.verify_adaptive
python -m benchmarks.verify_hybrid --local results/ncn/local
```

For the models and tests, use Python 3.11 and install the dependencies in a virtual environment.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -q
```

## Use the budget rule

Supply floating-point images shaped `[N, 28, 28]` scaled to [0, 1] and integer labels from 0 to 9. Keep evaluation images out of fitting. The default `variant="ncn"` reproduces the original inverse.

```python
import ncn

model, trace = ncn.fit_budgeted(train_images, train_labels, seed=0)
predictions = ncn.scores(model, test_images).argmax(dim=1)
```

The rule disables the 32 random inputs at exactly 80 labels. Other counts use the full-strength reference, `ncn.fit(train_images, train_labels, seed=0, variant="flat_graph_prototype")`. Only balanced pools of 80 and 640 labels were tested. The [first-neuron study](docs/NCN_PAPER.md#47-can-we-prevent-the-first-neuron-loss) explains the prototype and guarded variants. See the [image methods](docs/NCN.md) for the original and spatial networks.

## Reproduce the comparison

These runs require CUDA-enabled PyTorch. Missing MNIST and Fashion-MNIST data download to `data/`. Use `--out` to keep new runs separate from archived evidence. The recursive benchmark checks its overlapping fits against the archived guarded results.

```powershell
python -m benchmarks.ncn_guarded_benchmark --out scratch/ncn_guarded
python -m benchmarks.ncn_recursive_benchmark --out scratch/ncn_recursive
python -m benchmarks.ncn_adaptive --out scratch/ncn_adaptive
python -m benchmarks.ncn_adaptive --out scratch/ncn_adaptive --replay-budget
```

## Explore the repository

| Area | Start here |
|---|---|
| [NCN](ncn/) | [Growth and prediction](ncn/core.py), [guarded admission](ncn/guarded.py), [spatial filters](ncn/spatial.py) |
| [Benchmarks](benchmarks/) and [tests](tests/) | [Reproduction commands](docs/NCN_PAPER.md#reproducibility-and-artifacts). Run moved scripts as modules from the root, e.g. `python -m benchmarks.ncn_benchmark --help`. |
| [Recorded results](results/) and [figures](figures/) | Per-run metrics, checkpoints, plots and the compiled dictionary. Local data and scratch runs stay outside Git. |
| [Earlier experiments](docs/experiments.md) | [PCTK](pctk/), [MCN](mcn/), [patch classifiers](patches/) and [shared MNIST utilities](common.py) |
| [Chat and examples](docs/chat.md) | Run `python ncn_chat.py` and type `/models`. The [examples](demos/) include learned replies, authored programs, dictionary lookup and a weather rule. |
| [Text NCN](docs/TEXT_NCN.md) and [noise control](noise_only_meanings/README.md) | Byte prediction, grammar, dialogue and a test of meaning recognition from noise alone |
