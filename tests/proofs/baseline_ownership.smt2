(set-logic QF_UF)

(declare-const interrupted Bool)
(declare-const read-joined Bool)
(declare-const baseline-valid Bool)
(define-fun early-receipt () Bool interrupted)
(define-fun owned-receipt () Bool (and interrupted read-joined))
(define-fun launch () Bool (and (not interrupted) read-joined baseline-valid))

; Abandoning an interrupted wait lets the caller release paths during the read.
(push)
(assert early-receipt)
(assert (not read-joined))
(check-sat)
(pop)

(push)
(assert owned-receipt)
(assert (not read-joined))
(check-sat)
(pop)

; A completed worker cannot re-enable launch after interruption.
(push)
(assert launch)
(assert interrupted)
(check-sat)
(pop)

(push)
(assert launch)
(check-sat)
(pop)
