(set-logic QF_LIA)
(declare-const reserved Int)
(declare-const already-observed Int)
(declare-const newly-observed Int)
(declare-const consumes-own-reservation Bool)
(assert (and (>= reserved 0) (>= already-observed 0) (>= newly-observed 0)))

(define-fun clamp ((value Int)) Int (ite (>= value 0) value 0))
(define-fun start () Int (ite consumes-own-reservation 0 reserved))
(define-fun previous () Int (clamp (- start already-observed)))
(define-fun next () Int (clamp (- previous newly-observed)))

; The invariant holds initially and after observing another member.
(push)
(assert (distinct (clamp start) start))
(check-sat)
(pop)

(push)
(assert (distinct next (clamp (- start already-observed newly-observed))))
(check-sat)
(pop)

; A consumer debits observed files, with no additional charge for its own reserve.
(push)
(assert consumes-own-reservation)
(assert (> next 0))
(check-sat)
(pop)

; An observation larger than a reservation cannot reduce the charged occupancy.
(assert (< (+ already-observed newly-observed next) (+ already-observed newly-observed)))
(check-sat)
