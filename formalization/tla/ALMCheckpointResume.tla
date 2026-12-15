------------------------ MODULE ALMCheckpointResume ------------------------
(* Bounded TLA+ model of the two-file ALM outer-boundary checkpoint protocol
 * and contract-gated resume in ``examples/coil_clearance``.
 *
 * Faithfully models the exact two-step boundary commit in ``run_single_stage.py``
 * (``context.write_solver_checkpoint()`` -> ``alm_adapter.write_alm_partial_state()``),
 * where each file uses temp -> fsync -> atomic ``os.replace`` -> dir fsync:
 *   1. ``solver_state_checkpoint.json`` (SSOT for single-stage resume; embeds full ALM payload)
 *   2. ``alm_state.partial.json`` (secondary ALM transition snapshot)
 *
 * Models two sequential run actors (``Runs = {"r1", "r2"}``):
 *   - ``r1`` may crash while staging ``solver_state_checkpoint.json``, inside the
 *     two-file window AFTER committing ``solver_state_checkpoint.json`` and BEFORE
 *     committing ``alm_state.partial.json``, or while staging ``alm_state.partial.json``.
 *   - ``r2`` attempts to resume from ``solver_state_checkpoint.json`` and validates
 *     the 4-tuple contract (``scale_rules_digest``, bit-identical scales at restored
 *     DOFs, ``inner_options``, non-terminal) BEFORE mutating DOFs or trace files.
 *   - Once a terminal checkpoint is committed, no further boundary writes are allowed.
 *   - Stuttering ``Done`` covers completed/terminal states so TLC passes with zero
 *     deadlocks (without ``-deadlock``).
 *
 * Anti-vacuity: mutating ``ResumeFromSolver`` to read ``almDisk`` instead of
 * ``solverDisk`` breaks ``DurableGenMonotonic`` after a crash in ``"solver_committed"``.
 *
 * Replayed against live Python in
 * ``tests/formal/test_properties_hypothesis.py::test_checkpoint_atomic_write_crash_and_resume_contract_replay``
 * and ``tests/geo/test_single_stage_clean.py``.
 *)
EXTENDS Integers, FiniteSets

CONSTANTS
    Runs,         \* e.g. {"r1", "r2"}
    MaxGen,       \* e.g. 3
    DigestSet,    \* e.g. {"d1", "d2"}
    ScaleSet,     \* e.g. {"s1", "s2"}
    OptionSet     \* e.g. {"o1", "o2"}

VARIABLES
    activeOwner,      \* Runs (which process currently owns the output directory)
    runState,         \* "active" | "writing_solver_tmp" | "solver_committed" | "writing_alm_tmp" | "crashed" | "terminal"
    nextGen,          \* 1..(MaxGen + 1)
    solverTmp,        \* SnapDomain
    almTmp,           \* SnapDomain
    solverDisk,       \* SnapDomain (durable solver_state_checkpoint.json)
    almDisk,          \* SnapDomain (durable alm_state.partial.json)
    committedHistory, \* SUBSET ValidSnapDomain
    maxSolverGen,     \* 0..MaxGen
    maxAlmGen,        \* 0..MaxGen
    resumeStatus,     \* "idle" | "refused" | "running"
    resumedSnap,      \* SnapDomain
    dofsMutated,      \* BOOLEAN
    traceMutated,     \* BOOLEAN (TRUE only after resume passes all contract checks)
    liveDigest,       \* DigestSet
    liveScales,       \* ScaleSet
    liveOptions       \* OptionSet

vars == <<
    activeOwner, runState, nextGen, solverTmp, almTmp, solverDisk, almDisk,
    committedHistory, maxSolverGen, maxAlmGen,
    resumeStatus, resumedSnap, dofsMutated, traceMutated,
    liveDigest, liveScales, liveOptions
>>

EmptySnap == [gen |-> 0, owner |-> "none", digest |-> "none", scales |-> "none", options |-> "none", terminal |-> FALSE]
ValidSnapDomain == [gen: 1..MaxGen, owner: Runs, digest: DigestSet, scales: ScaleSet, options: OptionSet, terminal: BOOLEAN]
SnapDomain == ValidSnapDomain \cup {EmptySnap}

TypeOK ==
    /\ activeOwner \in Runs
    /\ runState \in {"active", "writing_solver_tmp", "solver_committed", "writing_alm_tmp", "crashed", "terminal"}
    /\ nextGen \in 1..(MaxGen + 1)
    /\ solverTmp \in SnapDomain
    /\ almTmp \in SnapDomain
    /\ solverDisk \in SnapDomain
    /\ almDisk \in SnapDomain
    /\ committedHistory \subseteq ValidSnapDomain
    /\ maxSolverGen \in 0..MaxGen
    /\ maxAlmGen \in 0..MaxGen
    /\ resumeStatus \in {"idle", "refused", "running"}
    /\ resumedSnap \in SnapDomain
    /\ dofsMutated \in BOOLEAN
    /\ traceMutated \in BOOLEAN
    /\ liveDigest \in DigestSet
    /\ liveScales \in ScaleSet
    /\ liveOptions \in OptionSet

Init ==
    /\ activeOwner = "r1"
    /\ runState = "active"
    /\ nextGen = 1
    /\ solverTmp = EmptySnap
    /\ almTmp = EmptySnap
    /\ solverDisk = EmptySnap
    /\ almDisk = EmptySnap
    /\ committedHistory = {}
    /\ maxSolverGen = 0
    /\ maxAlmGen = 0
    /\ resumeStatus = "idle"
    /\ resumedSnap = EmptySnap
    /\ dofsMutated = FALSE
    /\ traceMutated = FALSE
    /\ liveDigest \in DigestSet
    /\ liveScales \in ScaleSet
    /\ liveOptions \in OptionSet

\* Step 1: At an outer boundary, stage solver_state_checkpoint.json into a temp file.
\* Forbidden once a terminal checkpoint has been committed.
StageSolverTmp(term) ==
    /\ runState = "active"
    /\ nextGen <= MaxGen
    /\ ~solverDisk.terminal
    /\ solverTmp' = [
           gen |-> nextGen,
           owner |-> activeOwner,
           digest |-> liveDigest,
           scales |-> liveScales,
           options |-> liveOptions,
           terminal |-> term
       ]
    /\ runState' = "writing_solver_tmp"
    /\ UNCHANGED <<
           activeOwner, nextGen, almTmp, solverDisk, almDisk, committedHistory,
           maxSolverGen, maxAlmGen, resumeStatus, resumedSnap, dofsMutated, traceMutated,
           liveDigest, liveScales, liveOptions
       >>

\* Step 2: Atomic publish of solver_state_checkpoint.json (fsync + os.replace + dir fsync).
CommitSolverFile ==
    /\ runState = "writing_solver_tmp"
    /\ solverTmp.gen > 0
    /\ solverTmp.owner = activeOwner
    /\ solverDisk' = solverTmp
    /\ committedHistory' = committedHistory \cup {solverTmp}
    /\ maxSolverGen' = IF solverTmp.gen > maxSolverGen THEN solverTmp.gen ELSE maxSolverGen
    /\ solverTmp' = EmptySnap
    /\ runState' = "solver_committed"
    /\ UNCHANGED <<
           activeOwner, nextGen, almTmp, almDisk, maxAlmGen,
           resumeStatus, resumedSnap, dofsMutated, traceMutated,
           liveDigest, liveScales, liveOptions
       >>

\* Step 3: Stage alm_state.partial.json into a temp file from the same boundary snapshot.
StageAlmTmp ==
    /\ runState = "solver_committed"
    /\ almTmp' = solverDisk
    /\ runState' = "writing_alm_tmp"
    /\ UNCHANGED <<
           activeOwner, nextGen, solverTmp, solverDisk, almDisk, committedHistory,
           maxSolverGen, maxAlmGen, resumeStatus, resumedSnap, dofsMutated, traceMutated,
           liveDigest, liveScales, liveOptions
       >>

\* Step 4: Atomic publish of alm_state.partial.json; terminal commits halt further writes.
CommitAlmFile ==
    /\ runState = "writing_alm_tmp"
    /\ almTmp.gen > 0
    /\ almTmp.owner = activeOwner
    /\ almDisk' = almTmp
    /\ maxAlmGen' = IF almTmp.gen > maxAlmGen THEN almTmp.gen ELSE maxAlmGen
    /\ almTmp' = EmptySnap
    /\ nextGen' = almTmp.gen + 1
    /\ runState' = IF almTmp.terminal THEN "terminal" ELSE "active"
    /\ UNCHANGED <<
           activeOwner, solverTmp, solverDisk, committedHistory, maxSolverGen,
           resumeStatus, resumedSnap, dofsMutated, traceMutated,
           liveDigest, liveScales, liveOptions
       >>

\* Hostile fault: crash during temp staging OR inside the two-file window between
\* CommitSolverFile and CommitAlmFile.
Crash ==
    /\ runState \in {"writing_solver_tmp", "solver_committed", "writing_alm_tmp"}
    /\ runState' = "crashed"
    /\ resumeStatus' = "idle"
    /\ resumedSnap' = EmptySnap
    /\ dofsMutated' = FALSE
    /\ traceMutated' = FALSE
    /\ UNCHANGED <<
           activeOwner, nextGen, solverTmp, almTmp, solverDisk, almDisk,
           committedHistory, maxSolverGen, maxAlmGen,
           liveDigest, liveScales, liveOptions
       >>

\* Resume after a crash under successor owner ``newOwner`` from solver_state_checkpoint.json.
\* Validates digest, live scales at restored DOFs, inner options, and non-terminal
\* BEFORE mutating DOFs or truncating evaluation_trace.jsonl.
ResumeFromSolver(newOwner, reqDigest, reqScales, reqOptions) ==
    /\ runState = "crashed"
    /\ newOwner \in Runs
    /\ liveDigest' = reqDigest
    /\ liveScales' = reqScales
    /\ liveOptions' = reqOptions
    /\ IF /\ solverDisk.gen > 0
          /\ ~solverDisk.terminal
          /\ solverDisk.digest = reqDigest
          /\ solverDisk.scales = reqScales
          /\ solverDisk.options = reqOptions
       THEN /\ activeOwner' = newOwner
            /\ resumeStatus' = "running"
            /\ resumedSnap' = solverDisk
            /\ dofsMutated' = TRUE
            /\ traceMutated' = TRUE
            /\ nextGen' = solverDisk.gen + 1
            /\ solverTmp' = EmptySnap
            /\ almTmp' = EmptySnap
            /\ runState' = "active"
       ELSE /\ resumeStatus' = "refused"
            /\ resumedSnap' = EmptySnap
            /\ dofsMutated' = FALSE
            /\ traceMutated' = FALSE
            /\ UNCHANGED <<activeOwner, nextGen, solverTmp, almTmp, runState>>
    /\ UNCHANGED <<solverDisk, almDisk, committedHistory, maxSolverGen, maxAlmGen>>

\* Clean terminal/bounded completion (eliminates artificial dead ends at MaxGen or terminal).
Done ==
    /\ (runState = "terminal" \/ (runState = "active" /\ (nextGen > MaxGen \/ solverDisk.terminal)))
    /\ UNCHANGED vars

Next ==
    \/ \E term \in BOOLEAN : StageSolverTmp(term)
    \/ CommitSolverFile
    \/ StageAlmTmp
    \/ CommitAlmFile
    \/ Crash
    \/ \E r \in Runs, d \in DigestSet, sc \in ScaleSet, opt \in OptionSet :
           ResumeFromSolver(r, d, sc, opt)
    \/ Done

Spec == Init /\ [][Next]_vars

\* --- Caller-contract safety invariants ---

\* 1. Secondary alm_state.partial.json never overtakes primary solver_state_checkpoint.json.
TwoFileOrder ==
    almDisk.gen <= solverDisk.gen

\* 2. Committed generations never regress backward, and active runs never re-issue committed gens.
DurableGenMonotonic ==
    /\ solverDisk.gen = maxSolverGen
    /\ almDisk.gen = maxAlmGen
    /\ (runState = "active" => nextGen > solverDisk.gen)

\* 3. Every visible file on disk is empty or an exact committed tuple, with unique gen -> snapshot,
\*    and no snapshot is ever committed after a terminal generation.
NoTornOrPostTerminalHistory ==
    /\ (solverDisk = EmptySnap \/ solverDisk \in committedHistory)
    /\ (almDisk = EmptySnap \/ almDisk \in committedHistory)
    /\ \A s1, s2 \in committedHistory : s1.gen = s2.gen => s1 = s2
    /\ \A s1, s2 \in committedHistory : s1.terminal => s2.gen <= s1.gen

\* 4. Neither DOFs nor evaluation_trace.jsonl are mutated unless resume verified all 4 checks.
NoMutationOnContractViolation ==
    (dofsMutated \/ traceMutated) =>
        /\ resumeStatus = "running"
        /\ resumedSnap \in committedHistory
        /\ ~resumedSnap.terminal
        /\ resumedSnap.digest = liveDigest
        /\ resumedSnap.scales = liveScales
        /\ resumedSnap.options = liveOptions
        /\ solverDisk.gen >= resumedSnap.gen

=============================================================================
