# Concept-learning pilot: "how close am I to knowing the rule?"

A browser experiment (jsPsych 8) that pairs with the Bayesian learner notebook.
`index.html` is self-contained: jsPsych, plugins and the trial sequences are all inside it, with no other files needed.

## What a participant does (~15–20 min)

1. Consent (**placeholder text: replace it** with your approved consent form; search for `PLACEHOLDER`).
2. Instructions.
3. Three categories, one at a time (SHJ Types I, IV, VI in counterbalanced order). Each has a new picture set
   (shapes → bugs → houses) and a new made-up name (DAX, WUG, BLICKET).
   - 24 learning trials: picture → Yes/No → feedback (1.5 s). The 24 trials are 3 passes through the 8 items.
   - On trials 4, 8, 12, 16, 20, 24, **after** the Yes/No answer and **before** feedback:
     *"How many more examples do you think you'll need until you know the rule for sure?"* (0 = already know).
   - 8 test trials without feedback, then "describe the rule" + confidence (1–5).
4. Optional question about how they came up with their numbers, then debrief.

## Running it

**Locally / in the lab:** open `index.html` in Chrome. At the end, click **Download data** to save
`concept_pilot_<pid>_cond<k>.csv`.

**Online:** put `index.html` in a GitHub repo → Settings → Pages → deploy from main. Then send each person a link like

    https://<you>.github.io/<repo>/?pid=P01&cond=0

To save data automatically instead of downloading: create an experiment at https://pipe.jspsych.org (free, saves to OSF)
and paste its ID into `DATAPIPE_EXPERIMENT_ID` at the top of the script.

### Conditions (`cond` 0–11)

| cond | concept order | sequences |
|---|---|---|
| 0 / 6 | I, IV, VI | v1 / v2 |
| 1 / 7 | I, VI, IV | v1 / v2 |
| 2 / 8 | IV, I, VI | v1 / v2 |
| 3 / 9 | IV, VI, I | v1 / v2 |
| 4 / 10 | VI, I, IV | v1 / v2 |
| 5 / 11 | VI, IV, I | v1 / v2 |

For 12 people, give P01 cond 0, P02 cond 1, … P12 cond 11. Which physical feature (e.g. color vs. size) carries each
abstract dimension, and which value counts as 0, is randomized per person and saved in the `mappings` column.

## Files

| File | What it is |
|---|---|
| `index.html` | The experiment (built file, open/host this one) |
| `experiment_src.html` | Readable source. Edit this, then run `python3 build.py` to rebuild `index.html` |
| `sequences.json` | The 6 fixed item sequences (2 per type), labels, probe trials, model parameters |
| `model_predictions.csv` | Model measures at every trial of every sequence (λ=1, ε=0.1, θ=0.9) |
| `select_sequences.py` | How sequences were chosen (needs `rr.py` from the model notebook) |
| `build.py` | Inlines jsPsych + sequences into `index.html` (needs `npm install` of jsPsych 8 + plugins) |

## Data columns (one row per screen)

Key columns: `pid`, `cond`, `phase` (learn / probe / feedback / test / rule / …), `concept_pos` (1–3), `shj_type`,
`seq_id`, `trial` (1–24 within a concept), `item` (abstract item 0–7), `true_label`, `response_yes`, `correct`, `rt` (ms),
`probe_answer` (on probe rows), `rule_text`, `rule_confidence`, `features` (what the picture showed), `mappings`.

## Matching to the model

Join the `probe` rows to `model_predictions.csv` on `seq_id` + `trial`. Model measures at trial *t* are computed after
*t−1* examples and before trial *t*'s feedback, the same moment the question is asked.

- **Normative:** use `normative` from the CSV.
- **Heuristic (past performance):** compute it from the **participant's own** `correct` column (e.g. accuracy on their
  last 8 learning trials). `model_running_acc` is the model's own accuracy, used only to choose the sequences.

### How sequences were chosen

For each type, 150 random sequences were scored. At each probe, normative closeness and (1 − running accuracy) were
z-scored, and the 2 sequences where they disagreed most were kept. Example: in `IV-1` at trial 16 the model is 88% correct
over its last trials but still expects ~27 more examples before it knows the rule.
