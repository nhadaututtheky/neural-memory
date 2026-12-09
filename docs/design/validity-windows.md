# Validity windows

This is a design note. It does not add a feature. The recommendation is
**do not build a new validity-window system**.

A 40-case eval of current recall is below, repeated on five hash seeds
because result order moves. Default recall puts the new fact first on
10 to 12 of 34 updates. `prefer_recent` raises that to 23 to 25 of 34
and still leaves the old fact in the answer (the old wording is gone on
2 to 4 of 34). The code that already closes a neuron's `valid_until` is
what removes the old fact (25 to 27 of 34). A second data model would
not change that.

## What already exists

Bounds live on the neuron, in metadata, not in new columns:

- `_valid_from` and `_valid_until` (`Neuron.valid_from`, `Neuron.valid_until`)
- `Neuron.is_currently_valid`: both ends inclusive; a neuron with no bounds is always valid
- `nmem_remember` accepts `valid_from` and `valid_until` and stores them on the anchor
- recall's `_apply_validity_penalty` multiplies activation by 0.1 outside the window
- `_filter_fibers_by_anchor_status` drops a fiber whose anchor is outside the window
- `ReflexPipeline.query(as_of=...)` is the reference moment for that check, and it also limits neurons to `created_at <= as_of`
- `nmem_recall`'s `as_of` is documented as that created-at cutoff. The pipeline also uses the same argument as the validity reference
- fibers have a separate `time_start` / `time_end` (`_fiber_valid_at`). That is when the event happened, not how long the fact stays true
- status `superseded` / `expired` is dropped from default recall. `_superseded` in metadata maps to status `superseded`
- `prefer_recent` reorders matched fibers newest-first. It is off by default. It does not delete anything
- encode runs `ConflictDetectionStep`. A detected conflict can mark the old neuron `_disputed` and, if activation falls under 0.2, `_superseded`

None of this is license-gated.

## Eval

Harness: `docs/design/validity_windows_eval.py`. Each case is a fresh
in-memory brain, the real `MemoryEncoder`, then `ReflexPipeline.query`.
No embeddings. Synthetic sentences. 40 cases: 34 updates and 6 controls
where the fact never changes.

An update is two writes (three for the triple cases), separated by 20
minutes to 10 days, then the question "what is true now?". Six of the
updates also store three unrelated memories in between. Controls check
that a single fact is still recalled.

Two scores, both read from `answer` plus `context`:

- **Leads.** The current fact appears, and it appears before the old fact (or the old fact is absent).
- **Stale gone.** The current fact appears and the old wording does not.

"Stale gone" is the bar for a validity window. "Leads" is the bar for reordering.

Three conditions:

- **Default.** No flags.
- **`prefer_recent`.** The existing rerank, on the same result.
- **Window set.** After both writes, every neuron whose text contains the old wording gets `valid_until` just before the new write. This uses `Neuron.with_validity` and the recall path that already ships. It is not a new algorithm. On a correction that repeats the old name ("we no longer deploy to Heroku"), this also expires the new sentence. That is a flaw of closing by string match, and it is called out below.

### Results

Five runs, `PYTHONHASHSEED` 0 through 4. Counts are out of 34 updates.
Per-category counts move with that seed, so they are not listed as a
single score. The totals stay in a narrow band.

| Condition | New fact leads | Old wording gone |
|---|---:|---:|
| Default recall | 10–12 | 1–3 |
| `prefer_recent` | 23–25 | 2–4 |
| Existing `valid_until` set on the old wording | 25–27 | 25–27 |
| Controls (6 facts that never change) | 6/6 every seed | — |

Conflict detection marked **0** neurons disputed and **0** superseded on every seed. `conflicts_detected` was 0 on every update. The inferencer did not treat these pairs as contradictions, including the "We use A / We use B" sentences it is written for. It searches existing neurons for words from the new sentence, and the old sentence does not contain the new object.

The cases that stay wrong under all three conditions are the ones where the new sentence never enters the result, and the negations. A correction that repeats the old name ("we no longer deploy to Heroku; we deploy to Fly") is expired by the string-match probe along with the old sentence, so the window column there is a miss, not a clean replacement.

Controls are 6/6. The misses are not "recall dropped the memory". They are "the older sentence is still the one in front", or the newer sentence never entered the result (`stale_only`). `prefer_recent` only helps the first kind. A window only helps when the new sentence is still retrieved after the old neurons are closed. It does not pull in a sentence the graph did not return.

## Data model

Keep the bounds on the neuron. Do not add `valid_from` / `valid_until` to synapses.

A synapse says how two neurons are related. It does not say how long a fact is true. The fact is the anchor neuron (the sentence that was stored). Closing that anchor is what the fiber filter already does. A date on the synapse would not remove "We use Postgres" from the answer.

Do not reuse fiber `time_start` / `time_end`. Those mean "this happened then". A fact can be stored today about a state that started last month and ends next week.

Supersession, if it is ever written, is: the new anchor is the current fact, and the old anchor gets `valid_until` just before the new one (or status `superseded` when the caller names that id). The link, if any, is the existing `CONTRADICTS` or a pointer in `_superseded_by`. It is not a new column.

## How a replacement would be detected

**Explicit.** The writer says so. `valid_until` on the old memory, or a `supersedes` id on the new one that sets that bound. This is the only path the eval shows changing "old wording gone" (about 2 of 34 to about 26 of 34), and the mechanism is already in recall.

**Inferred.** Do not build this on these results. The current detector fired on 0 of 34 updates. A string match ("expire every neuron that mentions Postgres") is the probe above, and it is wrong for negations: the correction sentence contains the old name, so it expires too (0/5 on that set, and the window column is `miss` rather than `strict`).

## Migration

None. The keys are already in neuron metadata. A SQL column would duplicate them and would not change recall. Leave fiber time bounds alone.

## Recall

No new parameter.

- Default stays "valid now": a neuron with no bounds is included; a neuron outside its window is penalized and its fiber is dropped. That is today's code.
- History is the existing `as_of`. It already means "created on or before this moment" and, inside the pipeline, "judge the validity window at this moment". The MCP description only mentions the created-at cutoff. If this note is ever implemented, the description should mention the window too. That is a doc fix, not a new argument.
- `prefer_recent` stays optional and free. It is the right flag when both facts are present and the caller wants the newest first. It is not a validity window: the old wording was still there on about 30 of 34 updates.

## Free / Pro

Do not Pro-gate this. The fields, the remember arguments, the penalty, and `as_of` are already free. The eval's gap is on the default free path (the new fact leads on about a third of updates; the old wording is gone on almost none). Charging to make "what is true now" true would leave free recall wrong.

There is no Pro-only behavior that the numbers justify.

## Recommendation

Do not build it.

`prefer_recent` does not answer these correctly most of the time. It leads on 23 to 25 of 34 and still shows the old fact (old wording gone on 2 to 4 of 34). That is not a reason to add a model. It is a reason not to pretend ordering is validity.

The recall change people would notice (the old sentence disappears) already happens when `valid_until` is set: old wording gone moves from 1–3 of 34 to 25–27 of 34. Nothing in the default write path sets it, and automatic contradiction detection did not set it either (0 of 34, every seed). Building a new store, a synapse window, or an inferred supersede would not fix the cases where the new sentence is never retrieved, and a naive inferencer would damage corrections that repeat the old name.

If a later change is confirmed, the only piece that matches the eval is an explicit write: the caller names the old memory, and that anchor's existing window is closed. No new columns. Not inferred. Not Pro.
