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
(assert retained-pid)
(assert (not (or tree-member group-member)))
(assert (not (and observed-birth-time birth-time-matches)))
(assert counted)
(check-sat)
