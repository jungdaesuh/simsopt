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
 * A crash may happen in any phase:
 *   - while staging ``solver_state_checkpoint.json`` (orphan temp, disk unchanged),
 *   - in the two-file window AFTER committing ``solver_state_checkpoint.json`` and
 *     BEFORE committing ``alm_state.partial.json`` (leaving solverDisk ahead of almDisk),
 *   - while staging ``alm_state.partial.json`` (orphan temp, almDisk unchanged).
 *
 * After a crash, single-stage resume reads ``solver_state_checkpoint.json`` (NOT
 * ``alm_state.partial.json``) and verifies the 4-tuple contract (``scale_rules_digest``,
 * bit-identical scales re-evaluated at restored DOFs, ``inner_options``, non-terminal)
 * before mutating DOFs or advancing ``nextGen`` to ``solverDisk.gen + 1``.
 *
 * Anti-vacuity: mutating ``ResumeFromSolver`` to read ``almDisk`` instead of
 * ``solverDisk`` breaks ``SolverNeverRewinds`` and ``NoDuplicateGenOverwrite`` after
 * a crash in ``"solver_committed"``.
 *
 * Replayed against live Python in
 * ``tests/formal/test_properties_hypothesis.py::test_checkpoint_atomic_write_crash_and_resume_contract_replay``.
 *)
EXTENDS Integers, FiniteSets

CONSTANTS
    MaxGen,       \* e.g. 3
    DigestSet,    \* e.g. {"d1", "d2"}
    ScaleSet,     \* e.g. {"s1", "s2"}
    OptionSet     \* e.g. {"o1", "o2"}

VARIABLES
    runState,         \* "active" | "writing_solver_tmp" | "solver_committed" | "writing_alm_tmp" | "crashed"
    nextGen,          \* 1..(MaxGen + 1)
    solverTmp,        \* SnapDomain (uncommitted temp file for solver_state_checkpoint.json)
    almTmp,           \* SnapDomain (uncommitted temp file for alm_state.partial.json)
    solverDisk,       \* SnapDomain (durable solver_state_checkpoint.json)
    almDisk,          \* SnapDomain (durable alm_state.partial.json)
    committedHistory, \* SUBSET ValidSnapDomain (exact boundary tuples committed to disk)
    maxSolverGen,     \* 0..MaxGen (monotonic high-water mark for solverDisk.gen)
    maxAlmGen,        \* 0..MaxGen (monotonic high-water mark for almDisk.gen)
    resumeStatus,     \* "idle" | "refused" | "running"
    resumedSnap,      \* SnapDomain
    dofsMutated,      \* BOOLEAN (TRUE only after resume passes all contract checks)
    liveDigest,       \* DigestSet
    liveScales,       \* ScaleSet
    liveOptions       \* OptionSet

vars == <<
    runState, nextGen, solverTmp, almTmp, solverDisk, almDisk,
    committedHistory, maxSolverGen, maxAlmGen,
    resumeStatus, resumedSnap, dofsMutated,
    liveDigest, liveScales, liveOptions
>>

EmptySnap == [gen |-> 0, digest |-> "none", scales |-> "none", options |-> "none", terminal |-> FALSE]
ValidSnapDomain == [gen: 1..MaxGen, digest: DigestSet, scales: ScaleSet, options: OptionSet, terminal: BOOLEAN]
SnapDomain == ValidSnapDomain \cup {EmptySnap}

TypeOK ==
    /\ runState \in {"active", "writing_solver_tmp", "solver_committed", "writing_alm_tmp", "crashed"}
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
    /\ liveDigest \in DigestSet
    /\ liveScales \in ScaleSet
    /\ liveOptions \in OptionSet

Init ==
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
    /\ liveDigest \in DigestSet
    /\ liveScales \in ScaleSet
    /\ liveOptions \in OptionSet

\* Step 1: At an outer boundary, stage solver_state_checkpoint.json into a temp file.
StageSolverTmp(term) ==
    /\ runState = "active"
    /\ nextGen <= MaxGen
    /\ solverTmp' = [
           gen |-> nextGen,
           digest |-> liveDigest,
           scales |-> liveScales,
           options |-> liveOptions,
           terminal |-> term
       ]
    /\ runState' = "writing_solver_tmp"
    /\ UNCHANGED <<
           nextGen, almTmp, solverDisk, almDisk, committedHistory,
           maxSolverGen, maxAlmGen, resumeStatus, resumedSnap, dofsMutated,
           liveDigest, liveScales, liveOptions
       >>

\* Step 2: Atomic publish of solver_state_checkpoint.json (fsync + os.replace + dir fsync).
CommitSolverFile ==
    /\ runState = "writing_solver_tmp"
    /\ solverTmp.gen > 0
    /\ solverDisk' = solverTmp
    /\ committedHistory' = committedHistory \cup {solverTmp}
    /\ maxSolverGen' = IF solverTmp.gen > maxSolverGen THEN solverTmp.gen ELSE maxSolverGen
    /\ solverTmp' = EmptySnap
    /\ runState' = "solver_committed"
    /\ UNCHANGED <<
           nextGen, almTmp, almDisk, maxAlmGen,
           resumeStatus, resumedSnap, dofsMutated,
           liveDigest, liveScales, liveOptions
       >>

\* Step 3: Stage alm_state.partial.json into a temp file from the same boundary snapshot.
StageAlmTmp ==
    /\ runState = "solver_committed"
    /\ almTmp' = solverDisk
    /\ runState' = "writing_alm_tmp"
    /\ UNCHANGED <<
           nextGen, solverTmp, solverDisk, almDisk, committedHistory,
           maxSolverGen, maxAlmGen, resumeStatus, resumedSnap, dofsMutated,
           liveDigest, liveScales, liveOptions
       >>

\* Step 4: Atomic publish of alm_state.partial.json, then advance nextGen.
CommitAlmFile ==
    /\ runState = "writing_alm_tmp"
    /\ almTmp.gen > 0
    /\ almDisk' = almTmp
    /\ maxAlmGen' = IF almTmp.gen > maxAlmGen THEN almTmp.gen ELSE maxAlmGen
    /\ almTmp' = EmptySnap
    /\ nextGen' = almTmp.gen + 1
    /\ runState' = "active"
    /\ UNCHANGED <<
           solverTmp, solverDisk, committedHistory, maxSolverGen,
           resumeStatus, resumedSnap, dofsMutated,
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
    /\ UNCHANGED <<
           nextGen, solverTmp, almTmp, solverDisk, almDisk,
           committedHistory, maxSolverGen, maxAlmGen,
           liveDigest, liveScales, liveOptions
       >>

\* Resume after a crash from solver_state_checkpoint.json (the single-stage SSOT).
\* Note: almDisk is NOT rewritten at resume time — it stays at its prior committed
\* generation until the next outer boundary completes both writes.
ResumeFromSolver(reqDigest, reqScales, reqOptions) ==
    /\ runState = "crashed"
    /\ liveDigest' = reqDigest
    /\ liveScales' = reqScales
    /\ liveOptions' = reqOptions
    /\ IF /\ solverDisk.gen > 0
          /\ ~solverDisk.terminal
          /\ solverDisk.digest = reqDigest
          /\ solverDisk.scales = reqScales
          /\ solverDisk.options = reqOptions
       THEN /\ resumeStatus' = "running"
            /\ resumedSnap' = solverDisk
            /\ dofsMutated' = TRUE
            /\ nextGen' = solverDisk.gen + 1
            /\ solverTmp' = EmptySnap
            /\ almTmp' = EmptySnap
            /\ runState' = "active"
       ELSE /\ resumeStatus' = "refused"
            /\ resumedSnap' = EmptySnap
            /\ dofsMutated' = FALSE
            /\ UNCHANGED <<nextGen, solverTmp, almTmp, runState>>
    /\ UNCHANGED <<solverDisk, almDisk, committedHistory, maxSolverGen, maxAlmGen>>

Next ==
    \/ \E term \in BOOLEAN : StageSolverTmp(term)
    \/ CommitSolverFile
    \/ StageAlmTmp
    \/ CommitAlmFile
    \/ Crash
    \/ \E d \in DigestSet, sc \in ScaleSet, opt \in OptionSet :
           ResumeFromSolver(d, sc, opt)

Spec == Init /\ [][Next]_vars

\* --- Caller-contract safety invariants ---

\* 1. Secondary alm_state.partial.json never overtakes primary solver_state_checkpoint.json.
TwoFileOrder ==
    almDisk.gen <= solverDisk.gen

\* 2. Committed generations on disk never regress backward across any crash/resume sequence,
\*    and once active after a resume, nextGen is strictly ahead of solverDisk.gen (no re-issue).
DurableGenMonotonic ==
    /\ solverDisk.gen = maxSolverGen
    /\ almDisk.gen = maxAlmGen
    /\ (runState = "active" => nextGen > solverDisk.gen)

\* 3. Every visible file on disk is either empty or an exact previously committed tuple,
\*    and every committed generation has a unique snapshot (no conflicting overwrite).
NoTornOrConflictingHistory ==
    /\ (solverDisk = EmptySnap \/ solverDisk \in committedHistory)
    /\ (almDisk = EmptySnap \/ almDisk \in committedHistory)
    /\ \A s1, s2 \in committedHistory : s1.gen = s2.gen => s1 = s2

\* 4. DOFs are never mutated unless resume verified all 4 contract checks and resumed
\*    without regressing behind solverDisk.
NoMutationOnContractViolation ==
    dofsMutated =>
        /\ resumeStatus = "running"
        /\ resumedSnap \in committedHistory
        /\ ~resumedSnap.terminal
        /\ resumedSnap.digest = liveDigest
        /\ resumedSnap.scales = liveScales
        /\ resumedSnap.options = liveOptions
        /\ solverDisk.gen >= resumedSnap.gen

=============================================================================
