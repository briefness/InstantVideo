# Seedance Video Pipeline

Newly compiled flexible outcome shots declare `timing_observation=sample-indices-v1`.
Review schemas bind timing to 1-based supplied sample indices, with inclusive
activity runs; a one-frame witness is a point, not a positive-duration interval.
Request instructions, decode-time source/range validation and the shared shot/film
measurement use this contract. Legacy `sample-bounds-v1` records are interpreted
read-only: coincident activity endpoints are point witnesses only when grounded
in an actual supplied sample. Exact-duration legacy contracts still reject zero
intervals. Measurements retain conservative temporal bounds and union occupancy;
clipping cannot count a later result as a completed hold. Modes share facts and
retain the existing strict/normal delivery policy. Malformed evidence is blocked
before support verification; diagnostic records retain the cause and raw response.
The v30 evaluator prevents stale cached verdict reuse. No new model, upload or
video calls were made; this fixes evidence semantics, not demonstrated video quality.
See docs/validation/sampled-timing-20261118.md.

New workspaces freeze `identity-observations-v1`: immutable canonical identity
anchors remain review inputs; generation selects the latest clear identity crop
from an admitted take. Existing review requests collect known-character boxes
as well as new ones, without adding model calls. Accepted-record replay rebuilds
selection on resume; missing boxes retain the last reliable source, rejected
takes never advance it, and corrupt selected media fail closed. Old submitted
workspaces without a marker freeze `canonical-v1` instead of changing inputs.
Original-video receipts, all logical identity roles and Fast remain intact.

Replay evidence compares the actual submitted reference sources, not only the
adjacent clip. `dynamic-prefix-reuse-v2` requires multiple matched spatial-motion
transitions rather than a fixed two-second prefix; exposure-only changes and
static frames do not qualify. The 20261117_191039 third clip copies 1.75 seconds
from the first reference; the new offline formal review rejects it in both modes
before calling a model. This repairs a concrete input/history and evidence-scope
defect, not the provider's ability to obey choreography. Director/style methods
were present in all four requests; complex multi-shot skeletal control remains
unsupported. See `docs/validation/continuity-input-control-20261118.md`.

New allocated continuation requests use `source-catalog-v1`: unique authored
units and ordered scopes are transmitted once and referenced across planned
actions, completion criteria and spatial work. The expanded contract remains the
authority and cache fingerprint basis; a deterministic round-trip check proves
that no evidence, ordering or membership was removed. Conflicting source IDs fail.
The existing 64,000-character guard measures the actual transmitted JSON, with
size/hash diagnostics before any call. Historical cached inputs keep their
inline representation and fingerprints. Strict/normal policies, Fast, original
references and video budgets are unchanged. This fixes transport amplification,
not video-model accuracy; see `docs/validation/continuation-context-20261117.md`.

Observed-origin cut shots now compile an explicit successor operation; terminal
reference availability does not imply continuous extension. Original media and
identity bindings stay intact. Continuation motion still uses the recent tail,
but both visual observers receive the full bounded previous clip for comparison.
A local dynamic-prefix measurement can contradict a positive handoff judgment;
no match remains inconclusive. Strict and normal both stop confirmed near-copy
replay. Evaluator v29 binds this behavior; historical source files are untouched.
See `docs/validation/sequence-reuse-offline-20261117.md` for real evidence and the
unverified model-quality boundary.

New runs expose strict (default, stored as `reviewed`) and `normal` review modes
through the existing delivery option. Both review content. A shared decision
policy admits classified quality deviations only in normal mode, retaining the
negative observation, real handoff state and `reviewed_with_warnings` disposition.
Core content, identity, causality, invalid evidence and technical failures still
stop. Formal review rejection never authorizes an automatic paid retake. Modes
are frozen per workspace; normal provenance cannot be reused as strict approval.
Film timing, resumed clips and final reports use the same distinction between
evidence and delivery permission. Web creation offers these two modes; legacy
`preview` remains API/CLI/resume compatible and is still unreviewed. See
`docs/validation/review-modes-20261117.md` for offline evidence and limitations.

New flexible compilation marks `execution_semantics=intent-bounded-v1`.
Authored scope snapshots remain bound to the original plan, while both visual
observers receive goal text and local participant/target identities without
the authored maneuver prose becoming a second source of obligations. Explicit
user methods and admitted state requirements remain. Generation retains all
authored actions and dependencies but no longer emits advisory per-gesture
windows as execution clocks; exact/reference choreography is unchanged.

`sample-bounds-v1` measures causal ordering at the actual supplied sample
resolution. Distinguishable order, reversed order and aliasing are separate
outcomes; aliasing never becomes success or a malformed-response claim. Film
delivery preserves these measurements instead of flattening valid negative or
uncertain evidence into missing evidence. Historical unmarked contracts retain
their old semantics. This is not skeletal control over Fast's output and does
not prove improved choreography. See
`docs/validation/intent-bounded-execution-20261117.md` for the real replay,
offline validation and the motion-previsualization capability boundary.

The global invariant audit consolidates authority rather than adding scene rules.
New formal plans freeze `duration_limits` and solve target, tolerance, shot count
and configured capacity together; approximate budgets no longer preselect a
topology unable to reach the target. Old unmarked plans retain their allocation
algorithm and serialized shape. Identity creation sees the same feasible range.

Independent visual requests remain blind to first-observer claims, while v2
proofs separately bind the entire source observation consumed by delivery and
handoff. Changed observations cannot reuse a proof or trigger another call.
Structurally valid action/terminal unknowns are `semantic_uncertainty`; malformed
addresses, events and states remain source errors. Neither classification passes.

After provider acceptance, local materialization failures retain the existing
task identity and exit the creation loop. Delivery atomically binds its complete
master basis in the run manifest; export checkpoints are recoverable progress,
not an alternative source of authority. Missing progress is reconstructible only
from a bound basis. Before that commit, assembly uses accepted source clips.
Voiceover receipts bind request identity and actual audio bytes, so reassembly
reuses completed segments and cannot resend uncertain synthesis. These are
workflow guarantees, not proof of generative video quality. See
`docs/validation/global-invariants-20261117.md` for scope, counterexamples and tests.

Only explicitly selected preview delivery uses reference-only continuation:
actual frames/videos and source hashes stay bound, semantic handoff adaptation
requiring an accepted observed endpoint is not invoked, and no observation is
invented. Preview remains `technical_only` / `not_reviewed`; it does not gain
content acceptance or alter the default reviewed path. Disabling a global review
setting alone never grants this preview behavior. Completed voiceover cache reads
do not instantiate an engine or require credentials; new local initialization
failures occur before recording a dispatched synthesis attempt.

New compilation uses `grounded-requirements-v2`: the existing second visual call
receives the same local requirements and source pixels, without the first
observer's claims, chosen indices or terminal prose. It returns its own bounded
finding, requirement decision and frame references. Local decoding preserves
unknown/negative outcomes and source bindings; old witness decisions replay
unchanged and never authorize another call. This removes claim-fidelity as an
extra completion obligation, not uncertainty or the need for visible evidence.

New semantic duration modes distinguish exact targets from approximate budgets
(10%, integer inward rounding, at least one second, within existing 4–600 limits).
The existing story-identity call can allocate nonuniform shot durations within
that budget and configured provider limits. The resulting plan freezes before
shot authoring and remains the same through submission, review and export.
Historical unmarked plans retain exact allocation. See
`docs/validation/independent-requirements-and-duration-20261117.md` for raw replay,
cross-scene offline delivery, and the remaining real-quality limitations.

Planning, readiness, submission and the SDK now share configured execution
profiles in `provider_capabilities.py`. Creative camera speed never creates a
duration limit. The planner validates all frozen slots before creative calls and
passes the same capability context into their checkpoint-bound requests.
Submission preserves planned duration; shorter profiles fail before reservation,
instead of truncating the shot. Input-reference and motion-previs limits remain
separate domains. Historical failed workspaces are not rewritten or resumed.
See `docs/validation/execution-capability-boundary-20261117.md` for real-response
replay, cross-scene offline export, and the separate unverified quality boundary.

New flexible authoring binds `evidence_policy=witness-decisions-v1`. Generation
retains the original functional goal and the current shot's allocated scope;
local authored actions no longer replace the goal under required functions.
The existing independent visual support call separates observation credibility
from requirement fulfilment and cites actual source-frame addresses. A bounded
local decoder derives support/conflict/uncertainty and keeps cause and references
through persistence and resume. It cannot establish semantic truth by schema.
Historical unmarked judgments are not upgraded or retried; old unknown remains
unknown. No new judge, model change, threshold relaxation or paid call is added.
See `docs/validation/contribution-witness-20261113.md` for original replay,
cross-scene export checks, and the remaining video-quality limitation.

Formal shot authoring now owns a complete local response schema alongside the
Ark-compatible projection (`pipeline/authoring_contract.py`). Parsed responses
must pass this schema and JSON-number validity before checkpoints mark them
returned; raw text, parsed input and contract diagnostics remain available on
failure. New scene-unit schedules support explicit `opening: null` as absence,
including at capacity, without accepting empty action objects or inventing units.
Checkpoint admission errors are distinct from content errors, so rejected resumes
preserve the original failure stage and never resubmit. Historical workspaces are
not migrated. Fast and content acceptance are unchanged. Offline real-response
replay and three synthetic-service production/export paths passed; this is not
proof of future model validity or video quality. See
`docs/validation/authoring-contract-boundary-20261113.md` for scope and results.

Operation failures now preserve a bounded, typed cause chain independently of
content acceptance and retry authorization (`pipeline/operation_failure.py`).
Planning checkpoints optionally retain this evidence without changing successful
step identity or permitting failed/unknown requests to replay. Stream cleanup and
diagnostic persistence failures remain secondary to the original error. The
formal runner keeps the first `run_failure.json`; resume refusal cannot overwrite
it. Transport/HTTP CLI messages omit raw provider bodies and addresses. Existing
content rejection evidence, Fast settings, budgets and acceptance are unchanged.
Historical missing causes cannot be reconstructed. See
`docs/validation/operation-failure-boundary-20261112.md` for offline replay and limits.

Intent evidence now has a source-address wire format and a `source-spans-v1`
persisted representation. The request supplies the catalog; nonempty model
evidence selects one or more addresses. Local decoding binds each exact quote
to its document SHA256 and Unicode character offsets, validates order and source
scope, and retains the full brief for semantic interpretation. Goal, timing,
creative direction and ending consumers all preserve these segments. Existing
continuous quotes stay valid; old concatenations decode only when complete
catalog sentences map uniquely, exactly and in order. No fuzzy quote repair,
semantic approval or extra model call occurs. Historical workspaces are not
silently migrated. See `docs/validation/intent-source-spans-20261112.md` for the
real replay, 327-test offline validation and the separate preview-mode limitation.

New original-material submissions carry `provider-operation-v1`. The operation
separates temporal continuation from camera cuts, and identity operands from the
state predecessor. State derivations record the selected clip end separately
from the sampled observation timestamp. Only a retained end at the original end
(within one source frame) selects Fast's documented backward-extension dispatch;
interior or unknown selected ends remain semantic references. Fast dispatch is
textual, not a fabricated API task-type/crop parameter. Submission, provenance,
acceptance context and SDK revalidation share the operation; original media are
not removed, modified or re-uploaded. This fixes request intent, not proof of
video quality. See `docs/validation/provider-operation-20261112.md`.

New planning reviews use `planning-semantics-v13-catalog-goals`: goal evidence
is an ordered, unique subset of the current source action catalog. The local
schema and decoder share that catalog; Ark's schema projection strips cardinality
and uniqueness keywords, so provider output never substitutes for local checks.
Single-shot authoring still permits at most 12 beats; review transport retains
its existing 120-unit ceiling and v8 plans still partition into at most 24 units.
Cross-shot scopes use the review resource envelope, not a shot's beat limit.
Batch merge preserves source identities, order, participants and action snapshots,
then validates scope ownership and whole-goal coverage. It does not union separate
occurrences just because their goal text matches. v11/v12 cached reviews keep
their original capacity/semantics and never auto-upgrade or retry. See
`docs/validation/goal-evidence-catalog-20261112.md` for raw replay and offline limits.

New flexible authoring also marks `presentation_policy=local-reframe-v1`.
Protected regions are observations; a deterministic containing-window solver
handles geometry. `presentation_media` can crop a fixed, same-axis shot only
when actual output coordinates match the observed reference. Original provider
bytes and task provenance remain separate from the presented clip. Review,
temporal history, state/identity crops, film-rhythm evidence, preview and export
resolve the same presented bytes; reference coordinates map back to the trusted
original video. Missing or changed presentation artifacts fail closed. Cropping
cannot supply unseen viewpoints or establish semantic acceptance. Unmarked
historical runs retain their original interpretation. See
`docs/validation/presentation-media-20261112.md` for evidence and limits.

New flexible authoring also binds `continuity_evidence=temporal-window-v1`.
New goal-allocated continuations use `observed-entry-v12-temporal-evidence`:
nine timestamped frames from the previous accepted video's last two retained
seconds inform the existing continuity call. The observed motion and its
source manifest reach normal/safe generation prompts; authored actions and
camera intent remain unchanged. Hold/display shots participate too, so those
shots can now incur a continuity text call that previously was skipped.
The original provider video reference remains; these frames do not replace it.
Support v5 sees actual prior/current video samples in its existing call rather
than only testing consistency of potentially false textual observations.
Pixels, timestamps, scopes and video hashes bind caches; old unmarked runs keep
their protocols. This increases visual input, not video submission allowance.
See `docs/validation/temporal-visual-handoff-20261110.md`; offline dataflow tests
do not establish new model accuracy or a successful new final film.

New authored compilation uses `scene-instructions-v2`: the provider receives
only each shot's local work, while joint goals remain in the review contract.
The earlier v2 continuations bind `observed-origin-v1` under `observed-entry-v11-observed-origin`;
normal/safe prompts carry the actual physical endpoint instead of only a generic
reference instruction. Extra free-text entry advice is no longer executed by
that protocol. Camera intent stays separate from prior observed framing.
Boundary progress/camera questions share the existing observation and support
calls, with prior endpoint facts explicitly bound as evidence. Geometric camera
counterevidence persists even when another review item is unresolved. Cache
replay preserves per-criterion boundary rejections instead of restoring an
older positive aggregate label. Historical
generation/continuation records retain their original protocols. No new paid
retry, manual storyboard correction, model switch or acceptance relaxation.
See `docs/validation/observed-execution-boundary-20261110.md` for offline limits.

Unmarked support checks retain `observation-support-v4-evidence-context`. The factual
ending scene and terminal snapshot travel alongside per-goal observations with
source paths and temporal scope; plans and upstream pass labels are not evidence.
New decisions bind the complete input (requirements, context and sample indices),
not just matching quote substrings. Unknown/conflicting evidence remains unresolved;
protocol upgrades never authorize retrying failed checks. Historical quote-only
proofs retain their original semantics. No model, paid retry, acceptance threshold
or authoring changes. See `docs/validation/support-evidence-boundary-20261109.md`.

Legacy v1 continuations use `observed-entry-v10-reference-capability`. View eligibility
uses the authored same-axis target and actual observation pixels, not a framing
category guessed from free-text previous-camera prose. `execution_capability`
distinguishes derived first-frame pixels from official-original-video guidance;
the latter retains timestamp/window guidance and independent canonical identity
bindings, without uploading crops or claiming pixel-level framing enforcement.
Source/capability changes stop materialization. Existing v8/v9 caches reconstruct
their original inputs and semantics. No camera acceptance threshold or paid retry
policy changes. See `docs/validation/camera-reference-boundary-20261109.md` for
the actual anime failure, cross-scene tests and limits of offline evidence.

Historical flexible authored compilation used `generation_execution=scene-instructions-v1`.
Generation uses a separate shooting projection: local actions carry their exact
registered spatial anchors, placements, time windows, responses and source links.
Camera and staging share that projection with preview and submission preflight;
review mechanics no longer become video instructions. Required goals and review
criteria are unchanged. Historical v1/v2 requests remain reproducible, and safe
prompts retain their independent bounded path. This improves the representation
boundary, not a guarantee of model compliance or evidence of a passing film.
See `docs/validation/generation-instructions-20261109.md`.

New authored compilation emits `action_semantics=authored-v1`. Its actions,
participants, explicit empty targets, geometry and staging are already resolved;
legacy participant/default repair must not rewrite them during compilation,
persistence or generation. Visible characters are derived once from both action
participants and authored staging. The formal compiler copies its input and
checks semantic preservation after production-plan binding. Child action
contracts and both prompt profiles retain the same version, which participates
in review identity. Historical unmarked workspaces retain their old semantics.
No review threshold, model configuration or paid retry policy changes.
See `docs/validation/semantic-preservation-20261109.md` for raw replay and limits.

New authoring uses `story-context-v9-temporal-relations`. Time overlap and motion
provenance are independent: `timing` schedules sequential or overlapping work;
`motion_source=previous` alone claims a shared-participant motion handoff. The
versioned boundary preserves the legacy v8 interpretation for old callers and
does not migrate stored runs. All scene activities can express time relations;
first actions and mandatory final confirmation cannot overlap a missing or
unfinished predecessor. The compiled relation survives generation without
absolute timestamps, while review uses scoped event dependencies instead of a
global ordering of independent effects. No online repair or retry is added.
See `docs/validation/temporal-relations-20261109.md` for captured failure replay,
cross-scene tests and the limits of offline evidence.

Shared action vocabulary
distinguishes self-directed active `performance` from external `interaction`,
position/state `transition`, and sustained `hold`. A performance target is a
focus, not a recipient of an invented physical response. Controlled object
operations can use `response=state_change`; impact/evasion/deflection keep their
existing meaning. Author schema, compiler, timing, generation profiles and review
share these meanings. This closes an observed representational gap, not a claim
that future models will always select the right subject, target or classification.
User goals and causal/result review still apply. No text matching, automatic
reclassification, new model stage or paid retry is added. Historical incorrect
interaction/impact responses stay incorrect and are never migrated into approval.

Delivery is now a separate local transaction after the assembled master passes
the existing technical validation. `delivery-checkpoint-v1` binds the frozen
storyboard/options, configured video model, master bytes and unchanged content
acceptance report. The manifest pins the master receipt fingerprint; each
platform export records its own bytes and validation. Formal CLI/Web resume
reuses intact exports and rebuilds only missing/changed derivatives from that
master, without re-entering planning, video, TTS, mixing or visual review.
Temporary exports are validated before atomic replacement. Missing/corrupt
master or receipt stops without new external work. Existing workspace execution
locking owns the transaction. Historical workspaces without a receipt retain
their prior recovery semantics; no old film receives invented evidence.
This checkpoint starts after postproduction, so it does not yet cache TTS when
failure happens before a master exists. It is not a fix for text transport
outages or proof of generated motion/identity/camera quality.

Seedance-generated observation crops are not provider-trusted original materials.
`provider-original-materials-v1` preserves the actual task query response and the
unchanged local video hash. Identity crops and selected end-state observations
bind to the original video with a timestamp/region; the transport compiler uses
that original URL and explicit character bindings, not uploaded crop bytes.
Unedited official last-frame URLs may serve as first frames. Selected intervals
cannot be relabelled as official tails. Submission, acceptance and resume bind
the same material evidence; final request evidence is saved before reservation.
Source records are private and credential/gateway-bound, not platform permission
certificates. New submissions check the shorter original-URL lifetime and Fast
reference capacity; historical evidence remains time-independent. Privacy errors
stop without deleting references, and video SDK implicit retries are disabled.
Legacy generated crops without source receipts cannot be sent by the real API.
Offline transport/export tests do not establish cloud acceptance or film quality.
An input accepted in one request is not evidence that a later multi-source request
has been approved. The 2026-11-09 original-video refusal reproduces unchanged
identity/state URLs through the actual SDK; its platform-side trust decision is
still unresolved (docs/validation/original-video-privacy-20261109.md).
Submission diagnostics retain SDK, response-header and error-body request IDs
separately. Ark's exception request_id can be client-generated; it must not hide
server correlation IDs. Legacy diagnostics do not acquire invented source labels.

New text-guided planning freezes `completion_goals` during the existing initial
intent call, before detailed authoring. Each goal cites the unmodified request;
explicit user events/methods and minimal inferred story functions are distinguished.
Identity design and every shot author receive that same source-goal catalogue,
alongside the original brief; they no longer have to reconstruct the reviewer's
goal set independently. Authoring request diagnostics are saved before each actual
call (model, system/user content, schema, temperature and reasoning setting only),
so a failed response can be compared to its real request without credentials.
`planning-semantics-v10-source-goals` binds each required beat by reference only:
the program supplies its goal text and basis from that frozen catalogue. Authored
action prose, later poses and narrative prose cannot create new goals. Supporting
beats keep their direct same-shot links; all user goals must be covered across the
complete film, including after batched review. Execution stores only the referenced
goals under `completion_policy=source-goals-v1`. The shared preflight checks them
against the original catalogue.

Fresh intent requests no longer ask the model for an `exact/flexible` engine
selector. All new text-guided tasks use the registered scene-unit authoring
protocol; explicit paths, methods, order and poses remain user goals, not a
reason to switch to a single-actor legacy compiler. The existing `choreography`
field is an execution compatibility setting assigned by the program. Raw older
intent responses remain archived verbatim and can be replayed, but their label
cannot route a new task. Requested or explicitly configured reference-motion
retains exact execution. The explicit control setting participates in the intent
checkpoint input without rewriting the model's reading of the original request.
Historical saved plans keep their original protocol and fingerprints.

In this protocol, authored outcome claims are lossless generation suggestions,
not a second source of mandatory states. Explicit outcomes remain mandatory in
the frozen goals and original brief. Cause/response, identity, temporal work,
geometry and boundary review remain active. Visual evidence distinguishes an
event observed over an interval from a terminal snapshot at the schema-bound
last sample; an early completed event need not remain a pose until the final
frame. Invalid/unknown evidence still stops without retry; the raw response,
sample times and schema are persisted. No new model stage, video call, dependency,
keyword rule or manual plan repair is introduced. Offline tests establish these
program boundaries, not the accuracy of future goal extraction or visual models.
For admitted-intent review, camera instructions also use the existing bounded
camera compiler. Free composition/screen-position prose remains generation
guidance, not an alternate source of mandatory performer gestures. Camera motion,
framing, axis/composition constraints and explicit source goals remain checked.
Legacy unmarked review contracts keep their camera representation. The captured
213941 duplicate-key response remains invalid; this change does not establish a
fix for the provider's structured-output reliability.

Historical `planning-semantics-v9-completion-intent` reviews admit a
source-grounded functional goal or a direct supporting link for every authored
beat. Only the independent review writes `completion_policy=admitted-intent-v1`;
authors cannot choose it. Required goals cite user text, a forward dependency or
the shot's narrative change. Supporting choices must link directly to another
required goal in the same shot; self-links, chains, cycles and empty work fail.
The authored actions remain intact for generation. Review and continuation use
the admitted goals and fixed states, rather than promoting full action sentences,
planned end poses or blocking suggestions into additional obligations. Supporting
observations remain available for truthful end-state handoff without independently
vetoing completion. Explicitly required small actions/poses still have full authority.
No extra model stage or retry is added. Historical reviews retain their protocol,
fingerprints and results; the real failed run is not retroactively approved.

Historical independently reviewed flexible authoring uses compiler-owned
`result_policy=functional-v1`. User/continuity results remain fixed-state
obligations; response results use `result_functions`, and optional details keep
`result_directions`. All original claims survive. Normal/safe generation and
continuation preserve functional responses. The completion catalogue covers
every beat, including non-interaction scenes. Vision returns bound observations
with sample sources, not independent overall/action/result verdicts; dynamic
handoff fields reference those same final-sample observations. Unknown or invalid
evidence stops without a retake or automatic re-review, including on resume.
Historical unmarked workspaces retain their original contracts. Offline fixtures
exercise these boundaries; they are not fresh judgments of the recorded film.

Optional `creative_direction` now shares one frozen owner in DirectorIntent and
production slots. The initial runtime catalog in `pipeline/creative_direction.py`
contains 12 reusable methods, with 8 style and 8 director reference entries; the
50-style/52-director atlases remain broader research, not full runtime presets.
The existing intent call interprets the original request plus separate optional
`style_input`; no genre keyword fallback or extra model stage is added. Direction
contains source evidence, rationale, bounded methods/references and authored/cut
editing plus authored/native_only sound. Both storyboard authoring paths receive
the selection. Normal and policy-safe generation share controlled method text;
safe generation never re-inserts evidence/rationale. Selection and method text
bind contract fingerprints, and the catalog/schema digest binds planning recovery.
Missing direction stays omitted for historical request/fingerprint compatibility.
Explicit timing, reference/exact choreography and story outcomes keep authority;
direction does not change allocation or add aesthetic admission gates. Hard cuts
override automatic transitions; native_only bypasses automatic music selection
(an explicitly supplied music file keeps precedence). Existing action-mode cuts
remain. No new dependencies, model/config changes or live calls were made.

Explicit motion speed and playback treatment now travel independently from
interaction density as optional, source-grounded `motion_timing` in DirectorIntent
and production slots. `performer_tempo` (fast/natural/deliberate/unspecified) and
`playback` (real_time/slow_motion/unspecified) are separate: rapid movement may be
shown in slow motion; deliberate movement may be shown in real time. There is no
genre, model-name or dense-pacing fallback. The shared contract projects these
values into normal/safe generation and review; new fingerprints bind the choice.
Flexible directed performances distinguish causal story events from connected
motor gestures. Additional consequential actions must still be authored using
existing following units. Exact/reference choreography retains its constraints.
Absent/null direction serializes as absent, preserving historical contracts and
prompts. No numeric allocation, count quota, generation budget or media speed was
changed. Offline transport tests do not establish faster or better generated
movement. The original completed film `20261102_185751_201366` remains unchanged.

New scene-unit creation uses `story-context-v7-execution-timing`, retaining the
candidate result semantics introduced in `story-context-v6-candidate-results`. The schedule
binder marks result claims `review-required-v1` before any lowering. Every claim
is retained as a candidate, regardless of the author's optional legacy importance
annotation. `CandidateResolution` permits states without importance; old
`EntityResolution` and relative result types keep their prior interpretation when
not explicitly pending. Source maps preserve the original annotation. Existing
independent result admission alone chooses obligations versus performance
directions, and final provider preflight rejects unreviewed candidates before
reserving a paid take. This removes an early author-label gate; it neither invents
missing target states nor approves the real failed film. Raw responses and old
accepted contracts are not migrated.

Whole-film preview is now an explicit persisted delivery mode, separate from
submission policy. `RunOptions.delivery_mode` defaults to `reviewed` for new and
old workspaces; `preview` selects the existing technical-only generator path
without changing global configuration. CLI and Web expose the same option and
resume preserves it. Preview uses actual tail frames, never fabricated observed
states, and exports `preview.mp4` plus `delivery_report.json` with content marked
`not_reviewed`. The observed-film-rhythm gate remains in the reviewed path; it
cannot measure preview clips without observations. Budget, media readiness,
technical QA, provenance and recovery checks still apply. This separates complete
delivery from content acceptance; it does not establish cinematic motion quality
or approve any previously rejected take.

Visual review v24 derives cross-shot applicability from supplied previous-frame
evidence. With no previous frame, the provider schema omits boundary judgments;
the adapter uses neutral conjunction values internally and records observation_scope.
These values are not observations of successful continuity. With a previous frame,
null still means unavailable and false remains failure. Original model responses
stay in their immutable diagnostic files. A real first-shot replay still stops on
unresolvable temporal evidence; removing an inapplicable check does not approve it.

New reviewed continuations with authored staging use `observed-entry-v7-path-guidance`.
For an interaction entry, the continuation response is stored separately as
`observed_entry_path`; it does not overwrite the first authored action or results.
The existing staging projection carries this runtime suggestion and fingerprints
it for generation and acceptance cache identity. Policy-safe prompts omit it
explicitly. Planning previews remain pre-observation projections; runtime guidance
can therefore change their staging fingerprint without changing the action plan.
Saved v6 continuations retain their original reconstruction behavior, while
transition entries retain their existing adaptation behavior. This protects
information ownership; it does not prove a model's path suggestion is sensible.

New event-authoring requests distinguish creation types from storage-compatible
types. `AuthoredStoryArc` requires nonblank goal/stakes/turning_point/resolution;
`CreationShot` uses `AuthoredContinuityState` to require nonblank
location/subject/action_phase/camera at both ends of a shot. Schema generation
and local response parsing use those same creation types. These were already
downstream requirements, not new quotas or plot rules. Historical `StoryArcSpec`,
`ContinuityStateSpec`, and `AuthoredShot` retain their existing defaults and
compilation behavior. Decorative and inapplicable state fields remain optional.
New response validation may stop before a derived authoring summary exists;
original `planning_*_response.json` and decoded response artifacts are saved
before validation and remain the authoritative failure evidence.

Flexible authoring's spatial maps share the action identity registry:
`camera.screen_positions` keys are character/object IDs and `blocking` keys are
character IDs. The contextual schema derives both from the frozen catalog.
Before another shot is requested, scene binding uses the execution contract's
shared entity-reference traversal (with the authored action list as its input),
then registers referenced scene objects even when they appear only in staging.
Free position/orientation/composition prose is retained. Unknown keys remain
errors; captured failures are never renamed or stripped to pass. This closes a
producer/consumer reference gap, without altering timing, semantic acceptance,
legacy schemas or saved plans. Schema fingerprints invalidate incompatible
planning checkpoints; no automatic migration or resubmission is permitted.

New flexible authoring uses `story-context-v5-entity-results`. Each action's
`resolution.states` maps frozen entity IDs to lists of state/importance claims.
Result ownership does not depend on whether that entity is the actor or target
of the current action. The shared result compiler projects these claims into
the existing outcomes/scene_changes contract and retains source paths, repeated
claims and contradictions. The existing required target result and 16-total /
14-scene claim limits still apply; no new action or timing quota is introduced.
Legacy role-relative resolutions remain supported for historical compilation,
but are not accepted as a new scheduled response. Captured failed plans are not
migrated or repaired. Semantic review remains necessary: an entity key cannot
prove the associated natural-language statement is true.

As in `story-context-v4-staging`, initial framing comes from
the existing slot, while rich camera, blocking and per-shot mood remain generation
guidance (`generation_direction=authored-staging-v1`). Normal prompts preserve
that guidance; policy-safe provenance names its omitted free-text fields. The
same source fingerprint protects pending/accepted reuse. Initial blocking is no
longer overwritten using the final event's participants. Plan-only automatically
saves both request projections in `generation_preview.json`, without fabricating
future references or observed states.

`blocking.action_target` is an entity ID, not action prose. Its creation schema
and local scene binding share the existing frozen entity registry. Real
captures previously passed because compilation replaced invalid targets; they
now remain negative regression evidence. Do not edit those captures or treat
their old `planning_ready` state as validation of the new authoring protocol.

New flexible shots also select `media_selection=planned-prefix-v1`. Vision,
identity midpoint and continuation tail use the video-stream prefix retained by
the existing exporter, not audio padding or a subsequently discarded ending.
Original media remains intact; missing markers preserve legacy semantics.

As in `story-context-v3-entry-scope`, optional entry has two
complete response alternatives: omit `opening` and the first interaction cannot
link to an in-shot predecessor; provide a nonempty `opening` (`first` plus optional
`following`) and the first interaction may link to it. Both prohibit first-event
overlap. This survives provider schema projection without relying on array
`minItems`. Cross-shot movement remains in `start_state.open_motion`; no boolean is
silently reset and no captured failed response is repaired or migrated.

As introduced in `story-context-v2-scheduled-performance`, the existing
Production Plan now owns required interaction keys and terminal result display in
each response, rather than asking a variable action array to rediscover the slot's
minimum work. `authoring_schedule.py` derives this interface from the existing
slot and action types, then unfolds authored opening, required interactions,
optional following units and final hold into the unchanged `AuthoredShot` list.
It preserves creative text, ordering, relative weights, participants and links;
it neither creates missing actions nor caps interactions at the minimum count.
Whole-film timing remains owned by the existing compiler. A populated interaction
field is not semantic evidence: independent planning review still judges the cause,
reaction and requested result. Historical imports and exact authoring keep their
array representation; incompatible checkpoint inputs stop without migration or
automatic resubmission.

As in `story-context-v1`, story identity registers physical
`locations` once, and each shot selects a registered `scene_id`. Camera changes do
not require invented per-shot location names. Each registered scene object has one
`prop_roles` declaration (visible, persistent, or both); the compiler projects it
into the existing `key_props`/`continuity_props` fields. Character identity stays
separate. The catalog and projected lists share the existing 40-object bound.
The new schema drops unreachable legacy definitions and is sent through the
structured-output field once, not repeated in the prompt. Action/state prose,
semantic checks and the execution contract remain unchanged. Exact authoring and
historical imports retain their previous representation; failed raw responses are
never deduplicated or rewritten to migrate them into this protocol.

All live intent, authoring, visual-review and continuation JSON boundaries now
reject duplicate object keys. Visual review also requires exactly one completed
`stop` response; complete-looking JSON with an unfinished envelope is unavailable,
not an accepted verdict or a reason to pay for a retake. Historical review caches
retain their original evaluator semantics.
Visual and continuation responses are captured before validation in separate
diagnostic directories. They are never read as accepted verdicts or executable
entry plans. Explicit re-review preserves prior raw responses and existing media;
these diagnostics do not create permission for another paid video submission.

Scene-binding recovery distinguishes a captured `pending` candidate from an
`applied` judgment. Negative or locked-shot-rejected candidates survive recovery
without another model call or lock bypass. A pre-request record covers unknown
transport outcomes; legacy successful caches stay compatible. This uses the
existing workspace lock, not a new workflow engine.

Historical flexible event authoring binds adjacent motion through `link_previous` rather
than a second free-text `carry` cause. The author writes the concrete maneuver in
`action` and selects continuity; the compiler owns the immediate predecessor and
projects a directional link into the existing Action Contract. A first unit has no
in-shot predecessor; cross-shot motion remains in `start_state.open_motion`.
Overlap still requires an explicitly linked interaction with shared participants.
New formal responses must satisfy the same schema locally even if a provider
ignores it. Historical imports and exact authoring retain `carry` unchanged; no
saved plan or failed response is migrated. Checkpoint input fingerprints distinguish
the new request. This removes contradictory duplicated handoff prose, not all
possible semantic errors in the remaining creative actions or generated footage.

New scene-unit creation no longer asks for that boolean. Its interaction `timing`
is `sequential` or `overlap_previous`: an ordinary narrative response needs no
shared physical carrier, while real temporal overlap still uses the existing
shared-participant motion validator. Sequential means adjacent time, not a pause
or reset. `action` and `result` retain the maneuver and narrative response verbatim.
The creation-only adapter lowers timing into the unchanged execution contract;
old source fields mixed into the new wire format are rejected, never reclassified.
The next author call receives the preceding creation object, not its lowered
execution fields. Checkpoints fingerprint both the schema and this context, so
in-flight old responses cannot be silently reused with the new request.

Flexible outcome visual review now omits suggested event timestamps and the
authored activity schedule at the external observation boundary. Actual labeled
frames, ordered participants/results, creative brief and measured-duration
requirements remain. The shared Action Contract, saved plan and exact/reference
choreography retain their original schedule. Reviewer version v23 separates this
input protocol from old cached judgments; historical footage is not reclassified.

Submission scheduling uses the workspace's read-only `check_paid_take` before
preparing a new attempt or announcing a semantic retake. The atomic reservation
rechecks the same policy under the manifest lock, so preflight is not a spending
authorization and cannot race past the ledger. Polling an existing task skips
this check. Local recovery records its mode in `recovery_actions`, restores known
generation provenance and never substitutes a cache label for a provider model.
New sidecars also retain model and resolution; missing historical fields remain
unknown. These changes improve evidence and lifecycle correctness, not proven
cinematic performance. The real 20261101_140601_984099 Shot 1 remains rejected.

Explicit user endings now remain source-owned during event-story identity creation:
the identity response schema binds story_arc.resolution to the verbatim ending
evidence, and local validation enforces the same contract before requesting shots.
No-ending briefs retain creative resolution freedom. New final planning reviews
replace the bare outcome boolean with requested-outcome-v1: a relation (entailed,
contradicted, undetermined), references to actual final-shot result/state text, and
an explanation. User requirements and story summaries cannot prove themselves.
The existing admission call and internal verdict remain; no extra model calls or
retries were added. Versioned raw cache and evidence retain the source requirement;
historical caches keep their original contract without migration or re-review.
This prevents requirement rewriting and unsupported protocol approval. It does not
prove that a model's evidence interpretation is correct or that footage satisfies
the plan. Real video quality still requires observed-video validation.

This project turns a story request into a sequence of generated shots, then accepts only footage that can safely drive the next shot and the final edit.

New formal runs persist `planning_checkpoint.json` before each creative step and
after its complete return. Intent, identity and individual event shots can replay
after interruption; legacy draft/correction use coarser checkpoints. Replayed data
still passes the ordinary typed compiler, readiness and independent semantic review.
A returned step is not an accepted plan. Inputs, model/configuration and record
integrity must match; failed or outcome-unknown steps never retry on resume.
The existing workspace execution lock and an atomic planning record own progress.
Partial recovery applies only before a storyboard/shot ledger has been established;
a missing frozen storyboard cannot be silently regenerated. Historical diagnostic
files without this protocol are not adopted or rewritten as executable checkpoints.

Schema-bound calls through the shared storyboard transport now stream responses.
An incremental object-key guard closes a response on duplicate decoded keys in
the same object; partial raw content is preserved when a diagnostic sink exists.
The final JSON parser also rejects duplicate keys, including legacy wrapped JSON,
instead of allowing last-key-wins to overwrite a judgment. Missing stream finish,
refusal and transport failures cannot become accepted content or trigger a retry.
The formal authoring client disables SDK-level HTTP retries as well.
This is response integrity and early cancellation, not a repair of model output
or proof of provider reliability. The real text-only trial `20261101_021739_192672`
failed on a repeating first-shot response; its original evidence remains unchanged.

Authored action compilation separates character identity membership from required
visual participation. Every registered interaction target, including scene objects,
survives into `required_visible_entities`; objects are not promoted to characters
or face-reference subjects. Unused props and incidental decoration are not added
to that required set. Event geometry consumes authored body blocking, falling back
to existing camera positions; absent positions remain unspecified, never inferred
from prose. This projection happens at new authoring compilation, not during
historical workspace migration or review recovery.

New result-necessity reviews use `planning-semantics-v8-evidence-sources`: the program
binds every action and candidate result to a fixed response key before requesting
semantic judgments. The model does not generate source IDs or repeat source prose
to identify claims. A unit without candidate results needs no result admission;
a unit with candidates requires a judgment for every claim. Cause, classification,
whole-performance continuity and requested-outcome checks still apply. Raw wire
responses are cached before validation, including invalid/negative responses;
resume never implicitly retries them. Each classification selects a source from its
own enumerated domain: user text, readable forward continuity fields, or current
action/response text. Replaceable direction uses a null reference and explanation.
The program resolves user references to exact original text; the model provides
its reasoning separately. Composition distinguishes one necessity category from
mixed or uncertain categories; multiple details alone do not imply a mixed claim.
For new scene-unit plans with adjacent shots, `planning-boundaries-v1` replaces
the single wire `continuity_valid` with program-bound cut judgments. Each cut
includes the preceding completed actions/end state and the next start state/actions,
and requires separate state compatibility and action progression judgments with
references to both sides. Missing, contradictory or uncertain evidence cannot
approve continuity. Cross-batch cuts belong to the following batch; the next batch's
future edge is not reviewed twice. Existing scene-unit approval caches lacking this
evidence stop without overwrite or implicit model calls; unmarked legacy plans keep
their previous review contract. This enforces evidence coverage, not semantic truth.
Mixed/uncertain claims remain rejected, never split or reclassified automatically.
The same source catalog governs the response schema and decoding, including the
next shot across review batches. It binds references, not semantic truth.
Unversioned, v6 and v7 historical caches retain their original payload fingerprint and
validation rather than being migrated or repaired. The 2026-11-01 text-only trial
114005 failed review: a prose/object/out-of-range citation was accepted by the old
provider schema but rejected locally. The review also incorrectly treated
incapacitation as satisfying a requested death. The citation fix does not establish
semantic accuracy; the original trial remains failed and no video was submitted.
The later `20261101_144550_063903` failure cited authored results as user evidence
and marked those claims mixed. Its immutable replay remains rejected. V8 prevents
cross-domain references by construction, but cannot prove that a selected source
semantically supports a judgment. No new reviewer, retry, topic rule or video call
is introduced by this change.

Authored visual direction is preserved as optional `visual_description` through
typed persistence and normal provider compilation. Legacy `prompt_en` and
`scene_description` remain excluded from explicit-action prompt compilation;
policy-safe recompilation still excludes free-form visual prose. New visual
direction binds both submission provenance and acceptance context, without becoming
an action verdict. Absent fields are not injected into historical storyboards.
New reviewed-result continuation uses `observed-entry-v6-reviewed-results` to
project admitted outcomes for every entry type, including transitions and
compatibility-only entries. Existing cached versions reconstruct their original
input fingerprint and are not migrated or silently regenerated.

New v8 plans freeze explicit total duration and generated-shot count with verbatim
request evidence. The configured planning range is 4–600 seconds, each generated
shot 4–15 seconds; infeasible combinations stop instead of silently shortening the
film or changing the requested count. Legacy plan versions retain their allocation.
Long v8 semantic admission uses bounded batches of complete shots with prior-shot
context, final-batch outcome checks and fingerprinted resumable evidence.

## Language

**Action Contract**:
The authoritative description of one shot's physical cause, visible progression, permitted scope, and required endpoint. Planning, prompting, review, and retake instructions must compile from this contract.
_Avoid_: Combat rules, prompt rules, review rules

**Action Event**:
One ordered physical interaction inside an Action Contract, with its own actor, target, geometry, time window, effect/reaction times, and required visible result. Different events may exchange actor roles. Every event must be evidenced; a final pose cannot replace intermediate events.
An explicit response may be impact, evasion, or deflection; not every attack must hit. Adjacent events can declare a concrete flow from the preceding movement and overlap in time while their starts, ends and effects remain ordered. Overlap counts only once toward action duration. Flow is observed continuity of movement, not mandatory turn-taking or extra event count.
New v6 plans distinguish exact choreography from performance-guided choreography.
Exact reproduction and motion references retain strict paths/windows. Performance
guidance allows route and pacing variation while retaining every ordered cause,
participant, response, scope and required state change. Measured observation times,
not authored windows, establish interaction occupancy and result-hold capacity.
The original creative brief is independently checked; flexibility cannot remove a
user requirement. Existing workspaces have no new policy fields injected on load.
New flexible authoring uses `resolution`: a required `target_state`, nullable
`actor_state`, and explicitly classified `scene_changes`. The compiler binds the
primary owners to the event's roles and projects them into `outcomes` (entity/state).
Authoring may contain multiple statements about the same owner. Structural lowering
preserves each statement and its required/incidental obligation one-to-one, including
duplicates and contradictions; it neither merges prose nor deduplicates by entity.
New natural-language flexible plans mark authored results as candidates
(`review-required-v1`). The existing independent planning review classifies every
candidate as a user requirement, forward continuity dependency, minimal functional
response, or replaceable performance direction. Source paths and reasons are kept;
user evidence must quote the original request and dependency pointers must resolve
forward. Mixed/uncertain obligations or broken whole-performance continuity stop
before video submission. No extra author/reviewer retry stage is added.
The admitted execution copy (`reviewed-results-v1`) keeps every original statement
and stores direction paths. Generation retains them as suggestions; required state
projections, visual review, and observed-state continuation share the same filter.
Every cause/target response, user brief, final outcome, identity, camera and film
timing check remains binding. End poses do not independently recreate removed
state obligations. The original frozen storyboard remains the cache input;
admission is reproducibly derived on resume and recorded in `result_admission.json`.
Historical workspaces without this marker retain their original contract/verdict.
Classification remains a model judgment: protocol tests do not establish semantic
accuracy or prove fluent generated motion. The current 2D motion module remains
limited to single-contact fixed-camera unarmed blocking; text-guided runs are not
skeletal control.
Required primary claims enter `outcomes`, other required/optional claims enter
`scene_changes` (including optional primary details). `planning_lowering.json` records
source paths. Independent review still judges consistency and completeness. Historical
outcomes without the explicit scene_changes protocol retain unique-owner validation.
Creative prose shares a bounded description budget rather than short-label limits;
IDs, cardinality, numbers and execution constraints retain separate strict bounds.
The existing story-identity call freezes `scene_entities`; target and scene-result
IDs share that enum with the registered characters. Per-shot prop registrations
are derived from these frozen references, without fuzzy aliases or another call.
Registered scene objects/other characters may change in the same event; required
changes join the review obligations, while incidental details are optional and
must not hide a user requirement or a later shot's dependency. This distinction
is checked by independent planning review, not inferred from prose by the compiler.
Historical authored `outcomes` retain their strict ownership checks; no auto-migration.
The performance-v2 projection keeps suggested execution out of result admission; the
planning reviewer must explicitly attest outcome completeness/separation. Timing
uses sampled active intervals and sampling bounds. Uncertain timing interrupts
review with the original media retained, rather than authorizing a paid retake.
Legacy performance-v1 and exact/reference workspaces retain their original contract.
New result-bearing interaction entries use observed-entry-v5-bound-results:
continuation only asks for compatibility and an approach action; the program keeps
the fixed results rather than asking the model to echo them. Earlier continuation
protocols remain readable and retain their original fingerprints.
New v7 dense flexible plans retain the same minimum interaction total at film scope,
allowing per-shot weights to serve entry, progression and payoff. Weights express
preferences: the complete-film compiler allocates any missing interaction
milliseconds from available passive slack while preserving shots, actions and hold
floors. Prefix timings remain provisional; infeasible aggregate capacity still stops.
Planned totals and complete outcome evidence contracts are checked before generation. Before export,
raw observations bound to accepted media and contracts are recomputed over retained
edit windows; missing, uncertain or insufficient film evidence stops without retakes.
_Avoid_: Extra prompt keyword, entire shot duration

**Authored Action Unit**:
The event planner's private semantic input: one cause, its complete visible reaction,
one actor/target pair, and one effect description. Transition and hold units cannot
carry effects. The compiler derives execution phases, repeated geometry and exact
time windows before the existing Action Contract is validated. Relative weights
express pacing intent; compiled timestamps are planned constraints, not measured
motion or a promise of model adherence. Contradictory authoring stops without whole
storyboard rewrites. Legacy persisted contracts remain readable.

**Planned State**:
The intended visible state before or after a shot, fixed before generation and never rewritten to pretend that generated footage matched the plan.
Formal resume reads the frozen storyboard without manifest observations for planning
admission and scene binding. Execution restores accepted observations from the take
ledger in order; runtime progress must not invalidate the unchanged plan's review.
_Avoid_: Expected truth, canonical state

**Observed State**:
The visible state measured from one generated take, including uncertainty and deviations from the Planned State.
The v22 visual review protocol uses true/false/null observations: explicit unknown
pauses review and preserves the original take. Missing live identity/continuity
judgments cannot inherit legacy true defaults. Supplied references must exist and
identity images are bound to character IDs independently in generation and review.
_Avoid_: Generated plan, assumed state

**Canonical State**:
The accepted Observed State that may anchor later shots. Rejected or unreviewed takes never update it.
_Avoid_: Latest state, planned state

**Take**:
One paid generation result for a shot, retained with its prompt, review, and lineage whether it is accepted or rejected.
_Avoid_: Attempt, clip result

**Phase Endpoint**:
The visible state that completes the current Action Contract phase, including a preparation endpoint that does not imply impact or narrative payoff.
_Avoid_: Outcome, visible result

**Non-Physical Cue**:
A visible indicator such as aiming guidance, charge light, signal, or targeting overlay that communicates preparation without physically changing a target.
_Avoid_: Effect, impact

**Physical Effect**:
A visible contact, emitted action, propagated force, or environmental interaction capable of physically changing a target.
_Avoid_: Cue, preparation

**Narrative Outcome**:
The visible story consequence produced by an active interaction or preserved in its aftermath.
_Avoid_: Phase endpoint, camera change

**Paid Take Budget**:
The run-level authorization for new provider submissions. Reserving a new Take consumes authorization; polling an existing provider task does not.
New entrypoints freeze a completion-first policy: retries may spend only surplus
capacity after reserving one opportunity for each unsubmitted shot. Single-pass
allows at most one submitted Take per shot. Unknown submissions remain charged to
the local cap; released, definitely unsubmitted reservations do not. Old options
without a policy retain legacy behavior. This allocates opportunities, not success.
_Avoid_: Retry count, quality threshold

**Narrative Carrier**:
A concrete, filmable visual choice that expresses a Narrative Beat through readable behavior, coverage, a declared detail, or a visible endpoint.
_Avoid_: Mood, camera decoration

**Canonical Anchor**:
An accepted identity reference explicitly eligible to reset accumulated output-reference drift at a planned intentional cut.
_Avoid_: Previous tail, arbitrary keyframe

**Reference Chain Depth**:
The number of consecutive accepted output-tail handoffs since the last independent generation or Canonical Anchor.
_Avoid_: Shot number, retry count

# Execution projection audit (2026-11-01)

New complete flexible authored films persist `generation_rhythm=allocated-v1`.
The shared Action Contract now carries the already allocated interaction-time
union into normal and policy-safe generation as a pacing target. It is neither
a new per-shot gate nor an observation hint: whole-film admission still uses
actual independent video evidence. Missing markers preserve historical prompt
and contract fingerprints; exact/reference choreography is unchanged.
New scheduled camera choices come from the execution registry; unsupported raw
values stop at the response boundary without aliases, repairs or retries.
See the execution-projection section of `docs/adr/0001-single-action-contract-owner.md`.
This audit is offline only; no new hosted-model, video or upload authorization.

## Ordinary scene authoring (2026-11-02)

New text-guided flexible requests freeze `authoring_protocol=scene-units-v1`
in DirectorIntent and ProductionSlot. The program owns this optional marker;
the model cannot select it. Missing markers retain the historical route.
Interaction quotas express workload, not whether a scene can use a structured
timeline. Zero-quota scenes author a nonempty `first` plus ordered `following`
units, compiled through the same timed action representation as dense scenes.
They may contain no interaction, real interactions, or independent performers.
Registered objects can own passive movement/display without becoming characters.
Character blocking and physical interaction actors retain character registration.

New ordinary scenes receive the existing independent planning review before
provider preview; pending results still block execution. Both provider profiles
preserve the sequence's subjects and visible states (the safe profile deliberately
omits free choreography). All new shots receive the full preceding authored shot;
the historical batched route also receives its exact prior batch endpoint.
New scene-unit authors also receive exact completed story states, the preceding
terminal state, and all remaining production slots. These are projections of existing
authored facts and budgets, not inferred events or a manually supplied outline.
Camera changes do not imply replay or automatic trimming of completed actions.
Defaults no longer overwrite explicit coverage roles or treat `none` as a target.
No aesthetic gate, retry loop, automatic action rewrite or video submission was
introduced. Sequential authoring/review can require more text calls than the old
batch route; it provides explicit state handoff and shared execution semantics.
Original failed drafts remain unchanged and can still fail semantic continuity.
See `tests/test_ordinary_scene_contract.py` and the ADR for scope and evidence.

## Registered entity identity (2026-11-03)

Entity IDs are identities, not descriptive search queries. Shared resolution
decides exact identity, normalized identity, containment and permitted lexical
evidence in one pass. An exact registered ID is final, even when an exclusion
would remove it from alias candidates. Ambiguity is also final; it cannot be
resolved by retrying against a smaller character-only catalog. Exclusions limit
guesses, while existing reference and interaction validators enforce legality.

For scene-units-v1, key_props and continuity_props are declared IDs: trim and
deduplicate them without merging similar names. Historical descriptive props
retain their alias path. This keeps separate objects such as a panel and its
switch available to the same action/result contract. No action, result, timing,
review requirement or provider setting is rewritten by this correction.

The raw 105009 failure and its hashes are in
`tests/fixtures/real_exact_entity_failure.json`; offline tests replay the captured
responses unchanged through compilation and the formal planning entry point.
The latter supplies a separately annotated review because the original run
never reached that stage; it does not measure real review accuracy or video quality.

## Observation scope and unavailable evidence (2026-11-03)

The Action Contract derives `temporal_evidence=causal-order-v1` only for
scene-units-v1 outcome contracts with no local interaction/hold minimum and no
whole-film rhythm allocation. These still require visible causes, responses,
ordered progression, owned results and continuity; they do not request invented
subsecond measurements. Historical contracts, exact/reference choreography,
local budgets and allocated whole-film rhythm keep their measurement behavior.
Generation and review consume the same policy; no zero-second duration language
is emitted for order-only contracts. Required outcome text is unchanged.

`event_assessment.py` keeps content violations and measurement reliability
separate. Invalid mandatory timing remains unavailable, does not authorize
a retake, and no longer erases independently reported result failures. The
reviewer persists this assessment alongside original observations. A matching
invalid/uncertain timing record stops resume without another model call;
malformed records also stop. A merely unknown visual observation retains the
existing same-media resume path. A different media/contract/evaluator identity
cannot reuse a timing record.
The reviewer version is v25; old observations are not relabeled as new approvals.

The real 122429 source video and response replay remains a rejected result,
because the object endpoint differs from the contract. Removing an irrelevant
measurement obligation is not a fix for the generated picture. Fixed JSON and
hashes live in tests/fixtures/real_review_scope_failure.json; the real-media
test uses the original local file when present and never mutates the run.

## Generation owns local execution, not whole-film replanning (2026-11-03)

The captured 122429 preview hashes to the submitted prompt fingerprint. It
included the correct result, but the flexible-performance branch omitted each
event's source, effect region and spatial staging. Normal generation now carries
those existing fields alongside their own ordered action, scoped to that action
rather than the first frame. The reduced observation projection remains separate;
staging does not become another required result or a new review gate. Policy-safe
recompilation still omits free staging from rejected text. The formal authoring
compiler sets generation_execution=local-events-v1; historical shots without
this marker retain their previous bytes, including authored-staging-v1 tasks.

For independently admitted outcomes using local-events-v1, the provider receives
the allocated local actions and results, start state, narrative function, style,
tempo and existing duration policy. The original whole-film brief remains in
planning and independent review, but is no longer rebroadcast as a second story
to perform inside each shot. Pending and legacy contracts retain their old path.
The upstream plan must therefore carry the user's concrete requirements; this
change neither discovers omitted requirements nor repairs an inadequate plan.

In local-events-v1, camera.screen_positions is free composition/trajectory direction, not a
typed initial-state map. It stays intact in staging; normal/safe prompting and
visual invariants no longer derive initial hard locks by collecting its direction
words. Initial state and per-event space have distinct owners. Other identity,
camera, result, continuation and submission-budget checks remain in force.

The raw admission and provider provenance are retained in
tests/fixtures/real_generation_admission.json. Tests pair them with the original
request/response fixture, recompile the original authoring input and reconstruct
admission without editing actions or boundary states, replay the
four planned Fast payloads, and traverse SDK submission, continuation, export and
resume using isolated offline service annotations. These prove information flow,
not improved model adherence. The original failed video stays rejected; no new
model call, video submission or automatic retry is part of this verification.

## Goal-owned allocation instead of peer support graphs (2026-11-03)

The latest real run 221012 stopped during planning, with zero video submissions.
Its third shot contains the required sequence, but the review labels all five
units supporting and links two of them in a cycle. The overall approval prose
cannot authorize a missing structured goal. Original source and review bytes are
frozen in real_goal_support_cycle.json; six original author responses are in
real_goal_creation_responses.json. Old failed reviews remain failed.

The 20261103_230250_691952 footage exposed a second ownership conflict:
goal-allocation evidence units were still individually required to show an
effect and target reaction. Newly compiled goal-allocation contracts carry
`event_evidence_policy=functional-integrity-v1`: completion observations own
required work/response, while per-event evidence owns causal order, scope,
time and flow integrity. Old serialized contracts retain their original fields.
The camera failure in that footage remains a rejection.

`pipeline/reference_binding.py` owns image selection and observed-state merging:
intentional cuts carry state/identity as reference_image; seamless shots use
first_frame. Current shot camera survives both entry reconciliation and
continuation. Privacy fallback uses the same binding and cannot repeatedly
submit a state-only image as if it were removable identity. Reference-chain
depth follows actual image fingerprints, not the API role alone. Request and
review fingerprints still guard paid-task recovery; changed bindings do not
authorize replacement submissions. See docs/validation/goal-camera-offline-20261103.md.

New source-goal reviews use planning-semantics-v12-scoped-goals. The reviewer
answers under fixed goal keys, citing source-goal excerpts and the actual units
that collectively realize them. It no longer classifies per-unit necessity or
creates support edges between units. The compiler binds excerpts to source
intervals and distributes those references to their evidence units; whole-film
coverage is checked after batch merging. Multiple units can realize one goal,
and one unit can realize multiple goals. A joint cross-shot goal retains its
ordered source-unit scope: each shot owns only its functional contribution, not
a duplicate obligation to complete the whole event. Coverage verifies every
participating phase and its original source content. Explicitly ongoing goals
can still allocate a complete function separately to multiple shots.

goal-allocation-v1 observes each allocated function within its execution scope. Realization
observations link to those functions but do not add independent completion
obligations. Generation retains all authored actions. Normal/safe prompts,
continuation, mandatory causal events, observations, and final coverage share
the allocation. Existing interaction quotas, identity/camera/boundary checks,
explicit methods and independent terminal snapshots remain in force. Historical
v9/v10/v11 contracts and caches keep their original interpretation. v11 failures
are not migrated or retried. Normal and safe generation obtain obligations from
the shared compiler, not by recognizing human-readable prompt headings.

No new model stage, retry, source-storyboard edit, or paid submission is involved.
Source coverage proves traceability, not semantic entailment. A reviewer can
still misjudge whether evidence realizes a goal; offline annotations and test
patterns do not establish model accuracy or cinematic quality. See
docs/validation/scoped-goals-offline-20261104.md for the latest real-record replay,
formal four-clip export and compatibility results. Batch reviews still cite only
their visible units; independently meaningful source excerpts spanning separate
batches are merged and checked at whole-film coverage.

Newly compiled goal-allocation observations carry `requirements-only-v1`.
Realization entries remain compile-time links, not extra model questions with
missing action content. Required functions/fixed states and factual terminal
snapshots still own completion and handoff; camera, identity, causal order and
explicit methods remain independent requirements. Older serialized catalogues
without this marker keep their original observation schema.

For same-axis tighter intentional cuts, `reference_view` can execute the initial
view from an accepted tail. The existing continuation call (v8 only when eligible)
receives that exact image and may return a bounded viewport with required entity
regions, or null when the source cannot supply the view. The viewport is rendered
as a derived first frame; it is not a new identity anchor or evidence of video
acceptance. Original tail, full camera plan, viewport and output hashes retain
lineage across generation, fallback and recovery. Expansions, new viewpoints and
motion-reference reproduction are not simulated by cropping. Null keeps the
native generation route and its unchanged camera review. No extra model stage
or automatic retry is introduced. Local tests cannot prove visual localisation
or cloud generation quality.
Derived first frames compare composition from the first sample; only historical
unchanged-tail first frames retain midpoint comparison. See
docs/validation/view-execution-offline-20261104.md for the latest raw-video replay,
formal four-segment offline export/resume and final 2422-test regression result.

New goal-allocation continuations use v9 optional execution advice. Required
compatibility is checked independently of entry prose and crop availability;
unusable advice cannot become a new story obligation. Original authored actions
and required camera intent survive a declined proposal. View selection records
the unmodified proposal hash, validation issues and native/derived route, and
participates in generation provenance and restart checks. Source/cache/IO faults
and incompatible required continuity still stop. v6/v7/v8 caches keep their
original interpretation. Full input and raw response are retained for v9 replay.
See docs/validation/optional-execution-offline-20261104.md; offline service fixtures
verify delivery and failure boundaries, not future model visual quality.

Newly compiled flexible shots use `local-events-v2`: functional obligations and
camera lead the generation brief; authored local actions and visual direction
remain intact. `visibility_scope` distinguishes world inventory/persistent state
from required in-frame subjects in normal/safe prompts and visual review. Older
v1 workspaces retain their original request and interpretation.
For declared cuts in v2, distributed feature geometry can refute an unchanged
view despite a positive semantic camera observation. Changed/inconclusive
geometry never overrides a semantic rejection or proves the planned shot size.
Raw observations and source-bound measurements remain separate; resume remeasures
the original sample and rejects altered evidence without a model retry. SSIM is
diagnostic for v2 and retains its historical threshold behavior for old shots.
See docs/validation/scene-frame-offline-20261104.md for actual-footage negatives
and explicit offline delivery fixtures; no new cloud visual-quality claim.

## Observation support boundary (2026-11-04)

Functional visual observations retain their original statuses and prose in the
record. A candidate positive now requires an independent, single text support
check against the frozen completion/state criterion and its execution scope.
The checker does not receive upstream status labels. Exact source quotations
are validated; unknown/malformed evidence pauses without retry, contradictions
refute completion, and positive evidence cannot override an existing negative.
Semantic reviewer v27 binds the new evidence to its cache and replays it on
resume. This adds at most one text call per candidate positive, no video retry.
Offline annotations test protocol and flow, not model accuracy.

Fast original-video trust is a provider qualification, not a local HMAC grant.
The 20261104_141157_732393 run used the original video reference and was still
rejected by the provider; the account/Plan-side reason remains unconfirmed.
See docs/fast-original-reference-investigation.md. No model switching, reference
removal, new paid calls or edits to the original run are part of this repair.

The 152506 run exposed a real v26 support failure: empty content with length
termination. Support v2 is a finite classification protocol (one enum per
criterion), with non-thinking execution for supported Seed models. Full source
text is bound by code, not generated or selected quotes. Output capacity is
checked from the finite answer shape without increasing the previous ceiling.
Schema and execution parameters join the cache fingerprint; safe token usage
and finish reasons are persisted when supplied. A failed/started support record
for a video blocks new visual/support calls even after a version/model change.
This is not an authorization to rerun old failures. Offline annotated responses
prove protocol/flow behavior, not new online model accuracy or video quality.

## Submission uncertainty boundary (2026-11-04)

Create exceptions now preserve whitelisted diagnostics and immutable attempt
result records before budget/result transitions. Unknown acceptance stays
pending/interrupted with its reservation retained; resume must not recreate it.
HTTP 2xx response decoding failures without a task ID are also unknown, not
proof of rejection. Single-pass authorization counts all prior attempts even
when a definite rejection releases the money reservation. Existing task IDs
remain the only identity used for polling and downstream recovery.
The 190747 failure has no recoverable original exception/request ID. A read-only
Fast task listing returned all 30 currently visible items with no new task, but
this does not prove nonacceptance or billing. No new paid submission or manual
binding is authorized by that absence. See
docs/validation/submission-uncertainty-20261104.md for verification and limits.

## Local assessment scope (2026-11-05)

The 230344 real run returned a complete support response with an unknown joint
goal judgment, not a truncated or missing response. Visual review and support
now share assessment_scope's projection: completion is an entire local function;
contribution is only this shot's work, with the joint goal retained as context.
Other shots' authored units are not placed in the local execution question.
The frozen source contract, allocations and provider requests remain unchanged.
Support v3 persists valid judgments as returned before semantic assessment;
unknown/conflict remains distinct from transport/protocol failure. Reviewer v28
preserves that reason and original observations. Old failed records containing a
complete unknown response remain blocked without a new call or rewritten history.
See docs/validation/scoped-support-20261105.md for offline evidence and limits.

## Grounded spatial guidance (2026-11-10, historical v13)

The v13 authored shots declare grounded-diagram-v1. Reviewed temporal continuation
v13 can return optional spatial proposals within its existing call: an authored
action quote, existing entities, a source box and destination quadrilateral.
Code validates geometry and binds source pixels plus authored context; it cannot
prove that the visual model identified the right surface. The rendered diagram
is an additional advisory image, never a first frame, identity image, observation
or proof of completion. Original provider video references are retained. Ordinary
and policy-safe prompts separate reference responsibilities, and material limits
are checked against the physical provider manifest after source deduplication.
Old cached protocols are not migrated. Missing/occluded targets may yield no
proposal; changed sources or damaged caches cannot silently change a request.

The 190901 original request already named the correct destination, but video 2
placed the object elsewhere and was correctly rejected. This new channel closes
an input-representation gap, not a demonstrated provider-quality guarantee.
Cross-scene tests use explicit synthetic coordinates and services, with real
request assembly, export and recovery. No new model/video calls were made in
this implementation phase. See docs/validation/spatial-guidance-20261110.md.

## Spatial observation cannot author commands (2026-11-11)

The 131400 real run still failed at shot 2: wrong destination and unchanged
framing. Its v13 diagram incorrectly related the performer to the support and
also encoded unallocated holding behavior. Typed coordinates and a quoted action
did not establish correct semantic ownership. That failure remains unchanged.

New authored shots declare observed-layout-v1 and use continuation v14. The
spatial_observation module localizes fixed registered entities selected from
allocated local work; responses map IDs to observed polygons or explicit nulls.
There is no output port for new relations, destinations, performers or camera
goals. Authored actions remain the command authority. Source/context checks and
legacy byte compatibility remain. active_guidance owns auxiliary-image use;
an already selected pixel first-frame path takes precedence over an incompatible
optional map, consistently in materials and both prompt variants.

The map is still fallible model perception and advisory provider input, not
proof of a goal or hard spatial/camera control. No provider-quality improvement
is established by offline fixtures. This phase makes no new model/video calls.
See docs/validation/spatial-observation-boundary-20261111.md.
