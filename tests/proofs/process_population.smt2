(set-logic QF_LIA)
(declare-const tree-member Bool)
(declare-const group-member Bool)
(declare-const retained-pid Bool)
(declare-const observed-birth-time Bool)
(declare-const birth-time-matches Bool)
(declare-const resident-bytes Int)
(assert (> resident-bytes 0))

(define-fun retained-member () Bool
  (and retained-pid observed-birth-time birth-time-matches))
(define-fun counted () Bool
  (or tree-member group-member retained-member))
(define-fun old-sample () Int (ite tree-member resident-bytes 0))
(define-fun union-sample () Int (ite counted resident-bytes 0))
(define-fun separate-sums () Int
  (+ (ite tree-member resident-bytes 0)
     (ite group-member resident-bytes 0)
     (ite retained-member resident-bytes 0)))

; A reparented group member disappeared from the tree-only sample.
(push)
(assert group-member)
(assert (distinct old-sample resident-bytes))
(check-sat)
(pop)

; Adding scope totals independently would overcount overlapping membership.
(push)
(assert (> separate-sums resident-bytes))
(check-sat)
(pop)

; The union observes the group member and charges each PID at most once.
(push)
(assert (or (and group-member (distinct union-sample resident-bytes))
            (> union-sample resident-bytes)))
(check-sat)
(pop)

; An earlier PID alone, or a mismatched birth time, admits no process.
(push)
(assert retained-pid)
(assert (not (or tree-member group-member)))
(assert (not (and observed-birth-time birth-time-matches)))
(assert counted)
(check-sat)
(pop)

(declare-const known-at-shutdown Bool)
(declare-const observed-by-pending-sample Bool)
(define-fun selected-for-cleanup ((joins-sample Bool)) Bool
  (or tree-member group-member known-at-shutdown
      (and joins-sample observed-by-pending-sample retained-member)))

; A child can reparent and leave the group after its identity is sampled.
(push)
(assert (not (or tree-member group-member known-at-shutdown)))
(assert (and observed-by-pending-sample retained-member))
(push)
(assert (not (selected-for-cleanup false)))
(check-sat)
(pop)

; Join before final selection so the matching identity is settled.
(assert (not (selected-for-cleanup true)))
(check-sat)
(pop)

(declare-const identity-access-denied Bool)
(declare-const admitted-members-settled Bool)
(declare-const group-and-root-settled Bool)
(assert (=> identity-access-denied
            (and retained-pid (not observed-birth-time) (not (or tree-member group-member)))))
(define-fun old-cleanup-complete () Bool
  (and admitted-members-settled group-and-root-settled))
(define-fun cleanup-complete () Bool
  (and old-cleanup-complete (not identity-access-denied)))

; A retained process can be missing from the admitted set while still unverified.
(push)
(assert identity-access-denied)
(assert old-cleanup-complete)
(check-sat)
(pop)

; Settlement also requires a definitive result for each retained identity.
(push)
(assert identity-access-denied)
(assert cleanup-complete)
(check-sat)
(pop)
