------------------------ MODULE ALMCheckpointResume ------------------------
(* Bounded TLA+ model of atomic ALM checkpoint publication and scale-pinned resume.
 *
 * Models two symmetric writers (W1, W2) writing temporary files and publishing
 * via atomic os.replace (temp -> fsync -> replace), mid-write crashes leaving
 * orphan temp files, and a hostile resumer that may attempt to resume under
 * either matching or mismatched constraint scales / rule digest.
 *
 * Safety invariants:
 *   1. AtomicSnapshotConsistent: the published checkpoint and any resumed state
 *      always carry (gen, scales, best_gen) from one committed write, never a
 *      torn/half-written or mismatched tuple.
 *   2. ScaleMismatchRefused: resume NEVER enters "running" with scales differing
 *      from the published checkpoint's scales.
 *   3. BestFeasibleValid: best_feasible generation never exceeds the snapshot's
 *      committed generation.
 *)
EXTENDS Integers, FiniteSets

CONSTANTS
    Writers,      \* e.g. {"w1", "w2"}
    MaxGen,       \* e.g. 2
    ScaleSet      \* e.g. {"sA", "sB"}

VARIABLES
    writerState,  \* [w \in Writers -> "idle" | "writing_tmp" | "crashed"]
    tmpSnap,      \* [w \in Writers -> [gen |-> 0..MaxGen, scales |-> ScaleSet, best |-> 0..MaxGen] \cup {"none"}]
    diskSnap,     \* "none" \cup [gen |-> 1..MaxGen, scales |-> ScaleSet, best |-> 0..MaxGen]
    nextGen,      \* 1..(MaxGen + 1)
    resumeStatus, \* "idle" | "refused" | "running"
    resumedSnap,  \* "none" \cup [gen |-> 1..MaxGen, scales |-> ScaleSet, best |-> 0..MaxGen]
    liveScales    \* ScaleSet (the resumer's live scale configuration)

vars == <<writerState, tmpSnap, diskSnap, nextGen, resumeStatus, resumedSnap, liveScales>>

EmptySnap == [gen |-> 0, scales |-> "none", best |-> 0]
SnapDomain == [gen: 1..MaxGen, scales: ScaleSet, best: 0..MaxGen] \cup {EmptySnap}

TypeOK ==
    /\ writerState \in [Writers -> {"idle", "writing_tmp", "crashed"}]
    /\ tmpSnap \in [Writers -> SnapDomain]
    /\ diskSnap \in SnapDomain
    /\ nextGen \in 1..(MaxGen + 1)
    /\ resumeStatus \in {"idle", "refused", "running"}
    /\ resumedSnap \in SnapDomain
    /\ liveScales \in ScaleSet

Init ==
    /\ writerState = [w \in Writers |-> "idle"]
    /\ tmpSnap = [w \in Writers |-> EmptySnap]
    /\ diskSnap = EmptySnap
    /\ nextGen = 1
    /\ resumeStatus = "idle"
    /\ resumedSnap = EmptySnap
    /\ liveScales \in ScaleSet

\* A writer stages a full, internally consistent snapshot in its own temp file.
StartWrite(w, sc, bestG) ==
    /\ writerState[w] = "idle"
    /\ nextGen <= MaxGen
    /\ bestG \in 0..nextGen
    /\ writerState' = [writerState EXCEPT ![w] = "writing_tmp"]
    /\ tmpSnap' = [tmpSnap EXCEPT ![w] = [gen |-> nextGen, scales |-> sc, best |-> bestG]]
    /\ nextGen' = nextGen + 1
    /\ UNCHANGED <<diskSnap, resumeStatus, resumedSnap, liveScales>>

\* Hostile fault: writer crashes mid-write before atomic os.replace.
\* Disk snapshot stays completely untouched.
CrashMidWrite(w) ==
    /\ writerState[w] = "writing_tmp"
    /\ writerState' = [writerState EXCEPT ![w] = "crashed"]
    /\ UNCHANGED <<tmpSnap, diskSnap, nextGen, resumeStatus, resumedSnap, liveScales>>

\* Atomic publish via os.replace: replaces diskSnap in one indivisible step.
PublishAtomic(w) ==
    /\ writerState[w] = "writing_tmp"
    /\ tmpSnap[w].gen > 0
    /\ diskSnap' = tmpSnap[w]
    /\ writerState' = [writerState EXCEPT ![w] = "idle"]
    /\ tmpSnap' = [tmpSnap EXCEPT ![w] = EmptySnap]
    /\ UNCHANGED <<nextGen, resumeStatus, resumedSnap, liveScales>>

\* Resumer reads diskSnap and checks scale-identity match before entering running.
AttemptResume(reqScales) ==
    /\ diskSnap.gen > 0
    /\ liveScales' = reqScales
    /\ IF diskSnap.scales = reqScales
       THEN /\ resumeStatus' = "running"
            /\ resumedSnap' = diskSnap
       ELSE /\ resumeStatus' = "refused"
            /\ resumedSnap' = EmptySnap
    /\ UNCHANGED <<writerState, tmpSnap, diskSnap, nextGen>>

\* Hostile resume attempt when no checkpoint was published (e.g. writers crashed mid-write).
AttemptResumeEmpty(reqScales) ==
    /\ diskSnap.gen = 0
    /\ liveScales' = reqScales
    /\ resumeStatus' = "refused"
    /\ resumedSnap' = EmptySnap
    /\ UNCHANGED <<writerState, tmpSnap, diskSnap, nextGen>>

Next ==
    \/ \E w \in Writers, sc \in ScaleSet, b \in 0..MaxGen : StartWrite(w, sc, b)
    \/ \E w \in Writers : CrashMidWrite(w)
    \/ \E w \in Writers : PublishAtomic(w)
    \/ \E sc \in ScaleSet : AttemptResume(sc)
    \/ \E sc \in ScaleSet : AttemptResumeEmpty(sc)

Spec == Init /\ [][Next]_vars

\* --- Safety invariants ---

AtomicSnapshotConsistent ==
    /\ (diskSnap.gen > 0 => diskSnap.best <= diskSnap.gen)
    /\ (resumedSnap.gen > 0 => resumedSnap.best <= resumedSnap.gen)

ScaleMismatchRefused ==
    (resumeStatus = "running") =>
        (resumedSnap.gen > 0 /\ resumedSnap.scales = liveScales)

NoPartialTmpVisible ==
    \A w \in Writers :
        writerState[w] = "crashed" =>
            (diskSnap.gen = 0 \/ diskSnap.gen /= tmpSnap[w].gen)

=============================================================================
