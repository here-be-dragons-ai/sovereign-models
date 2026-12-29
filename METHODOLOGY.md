# Methodology

This scorecard rates open-weight language models on **sovereignty from a European point of
view**: who controls them, where they come from, what you may do with them, and how
transparent their making is. It also records whether they run on Apple Silicon with MLX.
It does **not** rate how good a model is. Capability will be shown next to the tier in a later
version, never mixed into it; otherwise every small open model would rank below every large
opaque one.

## Why these criteria

Once weights are downloaded and run offline, there is no runtime dependency on anyone:
cloud jurisdiction, data residency and the risk of a provider switching the service off no
longer apply. What remains is what is baked into the artefact: the **licence**, the
**provenance** (who trained it, from which base, on what compute) and the **transparency**
of data and training. The criteria follow from that.

There is no official EU definition of a "sovereign model". The ownership test borrows from the
"no control by non-EU entities" idea in the proposed Cloud and AI Development Act; the
openness tests follow the OSI Open Source AI Definition and the Model Openness Framework in
spirit, at a much coarser level.

## Criteria

| Criterion | Column | Values |
|---|---|---|
| Provider seat | `region` | `eu` (EU/EEA), `europe` (European, outside the EU/EEA: CH, UK, UA, ...), `non-europe` |
| Control | `control` | `independent`; `acquired-europe` (owner in Europe outside the EU/EEA, e.g. CH, UK); `acquired-non-europe`; `merger-pending-non-europe` |
| Origin of the weights | `origin` | `scratch`; `continued-own` (the provider's earlier model); `continued-european` / `finetune-european` (a European base); `continued-foreign` / `finetune-foreign` (a non-European base) |
| Licence | `license_class` | `osi` (Apache-2.0, MIT, CC-BY, CC-BY-SA and similar); `osi-aup` (such a licence plus a binding use policy, including a third party's policy the card binds the model to, e.g. Helium and the Gemma Terms of Use); `custom`; `nc` (non-commercial); `unclear` |
| Training data | `data` | `open` (published); `documented` (mix described); `undisclosed`; `unknown` |
| Training compute | `compute` | `eu`, `europe`, `non-europe`, `unknown` |
| AI Act training summary | `ai_act_summary` | `yes`, `no`, `unknown` (informative) |
| GPAI Code of Practice | `cop_signatory` | `yes`, `no`, `unknown` (informative) |

The AI Act summary and the Code of Practice are shown but do **not** affect the tier: the
first is a legal duty with an open-source exemption, the second a voluntary commitment
mostly signed by large providers.

### Rating rules for values that need judgement

So that equal evidence gets equal values, across European and comparison models alike
(`scripts/rubric_report.py` lists every model's value with its source notes, per field):

- **Training data**
  - `open`: across the whole lineage, the pre-training corpus is published as it was used (by
    the provider or others), and the post-training data is public or reproducibly described
    (subsampling with a released script or seed is fine); parts left out for licensing reasons
    are named. Public source datasets that were filtered or mixed without releasing the result
    make the data `documented`, not `open`.
  - `documented`: the provider names the main datasets or sources, or gives the composition
    with shares or token counts per source or domain, so that the mix could roughly be
    rebuilt. An EU AI Act training summary in the Commission's template counts when it names
    the main datasets.
  - `undisclosed`: only categories ("web, code, mathematics, licensed and synthetic data"),
    without names or shares; or nothing at all, once we have looked.
  - `unknown`: not yet looked into.
- **Origin**
  - `scratch`: pre-training starts from randomly initialised weights. Distillation from
    another model still counts as scratch; the teacher is listed under teacher models.
  - Post-training (SFT, preference tuning, RL) of the provider's own base keeps the base's
    origin: an instruct model of a family trained from scratch is `scratch`, whether the base
    was released with it or earlier.
  - `continued-own`: continues the provider's own earlier weights in pre-training: further
    pre-training, context extension, upcycling, pruning, or partial weight transfer, or reuse
    of an earlier generation.
    It counts as own weights only if the provider documents its own pre-training of that
    earlier model or of its lineage root (corpus, token count, own tokenizer, "from scratch"
    or "no model dependencies") and names no other provider's weights it starts from;
    otherwise the origin stays unknown.
  - `continued-*` / `finetune-*` with another provider's weights in the same sense;
    `finetune` when only post-training was done; whether only post-training was done must be
    stated, it is not assumed.
  - A statement that the model has no base model (e.g. "Model dependencies: NA" in an AI Act
    training summary) counts as from scratch.
  - A source that only says "pre-training and post-training" does not settle the question;
    it stays unchecked and does not count.
- **Licence**: a use policy makes a licence `osi-aup` only if it is binding: incorporated in
  the licence, or made a condition of access or use (e.g. accepted at a download gate). A
  policy that is only linked or recommended on the model card does not count, and only a
  binding policy can make the terms changeable (`terms_can_change`). A base model's licence
  makes a model `custom` only if the model is built on that base's weights; a model distilled
  from another model and bound to its terms by the card has a use policy (Helium).
- **Teacher models**: only models the provider names as producing training data or judging
  it; a model mentioned for comparison, as a borrowed chat template, or as the base being
  fine-tuned is not a teacher.

### The rubric as code

The rules above are also written as code (`scripts/rubric.py`). A value follows from answers to
small factual questions, for example "Did pre-training start from randomly initialised weights?",
"Are the main pre-training datasets named?", "Where did pre-training run?". Each answer cites a URL
and a verbatim quote (`data/evidence.csv`). Whoever reads the source, a person or a language model,
only answers the questions; the value is computed, and nobody sets it.

- **Quotes are checked mechanically.** `scripts/verify_quotes.py` looks for every quote in the
  archived version of the cited document (Wayback snapshot, else the live page; model cards add the
  raw README, arXiv pages the PDF) after normalising Unicode, quotes, dashes, hyphenation, spaces
  and case. An answer that can raise a value (a base model, "from scratch", named datasets, a site
  in Europe, a standard open licence) counts only if its quote was found.
- **Absences cannot be quoted.** "Not stated" and "no" record the document that was read. They can
  only lower a value, except for the licence questions, where "no extra conditions" can make a
  licence `osi`; those answers are covered by the human spot check.
- **The rubric overrules nothing silently.** Where the answers decide a field, `validate.py` fails if
  the stored value differs. Where they do not yet decide it, the value rests on `sources.csv` as
  before; `validate.py` reports how many values the rubric decides.
- **Language models only read.** They are one possible reader: they fill in answers with quotes
  (`scripts/extract.py sheet` produces the worksheet, `import` checks the answers). They never
  decide a value or a tier, and every answer they give is checked against its source by code.
- **People check a sample.** `scripts/review_sample.py` draws a stratified random sample of sources
  and rubric answers for a second, human reviewer; the share confirmed is the error rate we report.
  Finding a quote shows that the source contains it, not that it supports the answer; whether it
  does is what the reviewer checks.

## Sources

Every criterion except `region` and `license_class` needs a source in `data/sources.csv`
unless its value is `unknown`. Facts are stored at the level where they are true (provider,
family or model, see `data/schema.md`), so one source can back a fact for every model of a family.

Each source records **who published it** (`issuer`) and **whether we checked it** (`checked`):

| Issuer | Counts for the tier |
|---|---|
| `provider`: the model maker itself (model card in its own Hub organisation, its website, report or licence) | yes |
| `official`: public authority or official document (Commission lists, stock-exchange filings) | yes |
| `academic`: publications of research institutions by third parties: papers, studies and research trackers (e.g. AIAL, Trinity College Dublin) | yes |
| `press`: editorial media; press releases and PR wires are not press but the issuer's own statement (`provider` or `official`) | yes |
| `community`: individuals or third parties without editorial control | **no** |
| `hbd`: our own measurement | for the Mac columns only |

A source counts only if its issuer counts **and** `checked = yes`. Anything else is shown but
treated as `unknown` for the tier.

The issuer is not taken on trust: each provider lists its official Hub organisations, GitHub
organisations and web domains in `data/providers.csv`, and `scripts/validate.py` derives the
issuer from the URL where it can and fails on a mismatch. For the Hub, `scripts/classify_namespaces.py`
records whether a namespace is an organisation or a personal account and whether the Hub has
verified it. A Hub page outside the provider's own organisation is `community`.

Every source gets a Wayback Machine snapshot (`archive_url`), because model cards change. Licence,
parameter count, architecture and context come from the Hugging Face Hub API
(`scripts/fetch_hf_facts.py`). The context column is what `config.json` allows
(`max_position_embeddings`), which can exceed what the provider states and supports: Mistral
Small 4 allows 1,048,576 tokens against a stated 256k, Devstral Small 2 393,216 against 256k.
Where they differ, the model notes give the stated value.

## Tiers

Computed by `scripts/scorecard.py`, in this order:

| Tier | Rule |
|---|---|
| comparison | provider outside Europe (see below) |
| excluded | non-commercial licence |
| pending | licence unclear |
| **A** | open licence (`osi` or `osi-aup`), own weights (`scratch` or `continued-own`), control in Europe (`independent` or `acquired-europe`), training data at least `documented`, and either open training data or European compute; not if a third party's use policy can change the terms later (osi-aup with `terms_can_change = yes` where the policy is not the provider's own) |
| **B** | open licence and European lineage (own weights or a European base model), but not A: data and compute undisclosed, or control outside Europe |
| **C** | everything else from a European provider: a non-European base model or a custom licence |

Flags are shown next to the tier and never change it: outside the EU, owned outside the EU,
acquired / merger pending outside Europe, binding use policy (and whether it can change, and
whether a third party issues it), custom licence, non-European base model, our own work involved.
For origin, licence, data and compute, the Space marks whether the value meets the tier A
condition, and each model's page lists every tier A condition with the value that the rule read.
Both come from `tier_checks` in `scorecard.json`, which `scripts/scorecard.py` computes together
with the tier.

Whose use policy it is follows from the cited document: a policy on the provider's own domain or
Hub organisation is its own; any other (e.g. Google's Gemma terms that bind a model distilled
from Gemma) is a third party's. A provider's own policy that it can update is shown as a flag but
does not block A; a third party's does, because it ties the model to terms set outside Europe.

Ownership is treated like the seat: an owner in Europe outside the EU/EEA (Switzerland, the UK)
does not cap the tier and is only flagged, as a seat there is. Minority stakes (e.g. Microsoft,
Nvidia or a16z in Mistral) are recorded in the provider notes; they are not yet a criterion and
may become one when the Cloud and AI Development Act's notion of control is settled.

## Comparison models from outside Europe

To place the European models, the scorecard also lists current open-weight models from
providers outside Europe: the United States, China, Korea, Japan, India, Singapore, the United
Arab Emirates, Israel and Canada. They carry the same facts with the same sources and checks
(licence, origin, data, compute, control, teacher models, reproducibility, Code of Practice, AI
Act summary, Hub facts, MLX and llama.cpp support), but **no tier**: the tier criteria ask what a
model means for European sovereignty, and for a provider outside Europe the answer is already
given by its seat. Their tier is `comparison`.

- Selection: one or two current flagship open-weight releases per provider, instruction-tuned
  where available, from the provider's own Hub organisation, as of October 2026. The selection
  is not exhaustive; requests for additions are welcome as issues.
- The overview hides them by default; the switch "compare with models from outside Europe"
  shows them (`?world=1` links to that view). They are never added to the tier collections.
- The weekly check covers their Hub facts, chat templates and licence documents, but looks for
  new repos only at European providers.
- `region = non-europe`; `control = independent` means the provider is the company or institution
  itself. Parent companies, state funding and notable shareholders are in the provider notes,
  with sources.

## Informative criteria

Shown next to the tier, sourced like everything else, and **not** part of the tier. Decided in
#5 (2026-10-09) for teachers and reproducibility: almost every family that names its teachers
uses non-European ones, including all of tier A, so a teacher rule would describe the field
rather than separate it. Both stay visible so readers can weigh them.

- **Teacher models.** A European model trained on data generated by a non-European model
  inherits part of its behaviour; steering travels mostly through post-training data. Recorded
  per stage (pre-, mid-, post-training, judge) in `data/teachers.csv`. Judges are shown but do
  not count for `teacher_origin`. A model that is only mentioned is not a teacher.
- **Reproducibility** (`recipe`): whether training code, data, recipes and intermediate
  checkpoints are published, in the spirit of the Model Openness Framework.
- **Terms that can change** (`terms_can_change`): licences or use policies that refer to a
  version "in force" or "as updated", so the conditions can change after release.
- **Languages**: the languages the provider names and the count of the 24 official EU
  languages. Hub metadata is used only when nothing better exists; it is often incomplete.
- **Training hardware**: the accelerator vendor used for pre-training. There is no European
  alternative today; the column documents the dependency.

## Running on a Mac

- `mlx_vlm`: whether the latest mlx-vlm **release** (what `pip install mlx-vlm` gives) loads the original checkpoint, checked from
  `config.json` and safetensors headers without downloading weights
  (`scripts/check_mlx_support.py`). "loads" means the weights map onto the model; it does not
  test the output. The checked release is recorded; support that exists only on mlx-vlm's main
  branch or in a fork is named in the detail.
- `llama_cpp`: whether the latest llama.cpp release registers the architecture in its GGUF
  converter (`scripts/check_llama_cpp_support.py`). `fork only` means GGUF builds exist but
  upstream llama.cpp does not support the architecture, so they need a patched llama.cpp.
- `size_4bit_gb`, `size_8bit_gb`: parameters × 4.5 or 8.5 bits per weight (MLX affine
  quantization, group size 64).
- **Cache** (`scripts/memory.py`): bytes per token and totals at 8k, 32k and 128k, as MLX
  allocates them. The layout depends on the architecture: standard attention grows in every
  layer; sliding-window layers stop at their window; sparse-attention layers next to them
  (Kolibri 1.1) keep keys and values for the whole context, once per cache that several layers
  share, and the index that selects the keys is not counted; hybrid models (linear attention,
  Mamba) grow only in their attention layers; recurrent models (xLSTM) keep a constant state. MLA
  models are cached **decompressed** in MLX, so MLA saves no memory there (llama.cpp caches the
  compressed latent; its numbers would be lower). "n/a" marks contexts beyond the model's maximum.
  The Space adds the cache at the chosen context and cache precision to the 4-bit weights, plus
  1 GB, and compares the total with 75 % of the RAM.
- `mlx_build`, `gguf_build`: the most trusted existing build. The publisher is derived from the
  Hub namespace: `official` (the provider's own organisation), `curated` (mlx-community,
  lmstudio-community, ggml-org, unsloth), `organisation` (any other organisation, ours included:
  `hbd` ranks like any other organisation), `individual` (a personal account), in that order;
  ties by downloads.
- `template_check` (`scripts/check_chat_templates.py`): the chat template of every MLX and GGUF
  build against the original's. Poisoned chat templates are a documented attack class
  (arXiv 2602.04653): logic in the template that no weight scanner sees. GGUF templates are read
  from the file header with range requests. `identical` means the same source after whitespace
  normalisation; `equivalent` means the source differs (quoting, escapes, layout) but renders
  the same text for a fixed set of test conversations (system prompt, several turns, tool
  definitions, calls and results; date fixed); `differs` means the rendered text differs, with
  a diff in the dataset. Most differences are version drift: the provider changed its template
  after the build was made. `needs review` means the build adds a construct the original
  does not have (date or time, randomness, conditions comparing message content with a
  literal, URLs, encoded blobs, very long string literals); it calls for a look, not a verdict.
  A build we have looked at and found benign is recorded in `data/template_reviews.csv` with
  the template's hash and a note; it then shows the status of the comparison with the verdict
  as reason, until its template changes.
  `not checked` gives the reason, often that the original publishes no chat template (Mistral
  uses mistral-common). The model column shows the worst status of its builds.

## Verified MLX builds

A build is marked **verified** when its chat template is `identical` or `equivalent` to the
original's, and its measured quality stays close to the original: on every text set of the
quality measurement (Wikipedia, Calibration v5, chat, tool calling, FLORES in 23 EU languages)
the mean KL divergence is below 0.05 and either at most 5 times the noise floor (the original
run against itself) or at most 0.005, and no multiple-choice set loses significantly (paired 95%
interval below zero). The absolute floor of 0.005 keeps the ratio from failing a build on a set
where the noise floor is close to zero. Measured so far: our own builds; method and results in
local-sovereign-mlx (`docs/quality-method.md`). Unmeasured builds show no label.

## Changes and re-checks

Every build compares its result with the previous one and appends each changed value to
`data/changes.csv` with the date; a tier change needs a written reason or validation fails. The
Space marks models changed in the last 30 days and lists the recent changes. Releases of the
dataset carry a date tag (e.g. `2026-10`).

Every model row is pinned to the commit of the original repo that it describes (`hf_revision`,
read on the day in `hf_fetched`): licence tag, gating, parameter count, architecture and context
come from exactly that commit. The rubric answers are pinned differently, through the archive
snapshot of the document each one quotes. A later commit is not covered by the row; to get the
weights a row describes, download the repo at that revision. The same pin is the version of the
model in the CycloneDX export (`scorecard.cdx.json`, mapping in `data/schema.md`), which carries
the scorecard into supply-chain tools: a model listed there under its `pkg:huggingface` purl
brings its tier, control, base model, teachers and sources with it.

Every Monday a GitHub Action re-reads the Hub facts (licence, gating, size, context, and the
repo's current commit, which moves with any change to card, config or weights), the chat
templates of all builds, the hashes of all licence and use-policy documents, and the repos of
every tracked provider, and checks the latest mlx-vlm release on Apple Silicon. It never changes
the data: the differences against the published state go into one issue labelled `review`, which
every run rewrites and closes when nothing differs any more. What needs a decision comes first
(licence documents, quotes, chat templates, changed facts, new repos, providers whose ownership
is in motion); repos that only moved to a new commit are listed below. A document that cannot be
fetched in a run keeps its last result, with the date of that check, and is listed as not
re-checked; a failed download is not reported as a changed licence or a missing quote.

## Limits

- The tiers describe artefacts and their makers, not model quality or safety.
- Absence of evidence is not evidence of absence: `unknown` often means "not stated on the
  model card", and providers may know more than they publish.
- Ownership changes. A model released before an acquisition stays usable under its licence;
  the flag tells you who controls future releases.
- Synthetic training data generated with other models is noted where the card states it, but
  is not yet a criterion.

## Corrections

Entries are compiled from public sources; providers are not asked before an entry is published.
Every model page in the Space links a correction form, and providers are welcome to use it:

- in public: the issue form "Correction" on GitHub (name the model, what is wrong, and a source
  for the correct fact if there is one), or a pull request against `data/scorecard.csv` and
  `data/sources.csv`;
- not in public: the contact form on https://here-be-dragons.ai/contact.

A report is checked against the sources. Where an entry turns out to be wrong or outdated it is
corrected, and the change is logged with its reason in `data/changes.csv`. A provider's statement
counts as a source like any other provider document; where it is not published elsewhere, the
entry says so.

## Use of AI

The rubric answers in `data/evidence.csv` were read from the sources by language models from
Anthropic (United States): Claude Opus 5.5 (model id `claude-opus-5-5`) from October 2026 and
Claude Fable 5.2 (`claude-fable-5-2`) from 2026-11-21; since then new releases have been read by
one or the other of the two. The `by` column records the model for every answer. A model from
outside Europe reading the evidence for a European sovereignty scorecard is a fair point of
criticism; it is contained as follows:

- The model only answers factual questions with a verbatim quote and a URL. It never sets a
  value or a tier; values follow from the answers by code (`scripts/rubric.py`).
- Every quote is checked mechanically against the archived document (`scripts/verify_quotes.py`);
  an answer that can raise a value counts only if its quote is found, and only from a source whose
  issuer counts.
- The readers had no access to the stored values, and ambiguous questions found in pilot runs were
  rewritten and asked again.
- A person checks a stratified random sample of quoted answers and of answers that state an
  absence (`scripts/review_sample.py`); the share confirmed is reported here.

The result will be reported with the sample size and its composition (quoted answers, absences),
and with two error rates kept apart: errors in individual values, and errors that would change a
tier. Each error found is corrected and logged in `data/changes.csv` like any other correction.

Human spot check: in progress (sheets in `reports/spot-check-rubric-2026-10-30.md` and
`reports/spot-check-absences-2026-10-30.md`, 40 quoted answers and 20 absences); the result will
be stated here.

## Privacy

The dataset contains public information from the Hugging Face Hub about builds of the listed
models: namespaces (organisations and personal accounts), download and like counts, and the chat
templates in the published files, with the result of comparing them with the original. It is
processed to show users which builds are faithful to the original (legitimate interest in the
integrity of model distribution). Personal accounts are recorded by their namespace only; their
display names are not stored. No other personal data is collected. To have a namespace removed
or a result reviewed, open an issue or write to the contact on https://here-be-dragons.ai/contact.
The privacy policy of the operator is at https://here-be-dragons.ai/datenschutz.

A template result of `differs` or `needs review` describes a difference from the original's
template or a construct that calls for a look, and does not judge the build or its publisher.
Many differences have ordinary reasons, such as a fixed bug or another format for tool calls.

## Not legal advice

Licence classes and tiers are a classification of published facts, not legal advice. Check the
licence and any use policy yourself before you rely on them.

## Our own work

here be dragons publishes MLX builds and contributes to model ports. Where that touches a
model, the `hbd_involvement` column says so, and the same rules apply as for everyone else.
