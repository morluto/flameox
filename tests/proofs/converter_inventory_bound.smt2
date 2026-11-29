(set-logic QF_LIA)
(declare-const directory Bool)
(declare-const separate-count-present Bool)
(declare-const admitted-count Int)
(declare-const observed-count Int)
(assert (and (>= admitted-count 0) (>= observed-count 0)))

(define-fun copied-files () Int (ite directory admitted-count 1))
(define-fun old-bound () Int (ite separate-count-present admitted-count 1))
(define-fun bound () Int (ite directory admitted-count 1))

; A multi-file conversion has member identities even without a separate count.
(push)
(assert (and directory (not separate-count-present)))
(assert (> copied-files old-bound))
(check-sat)
(pop)

; Exact copies, including empty directory inventories, fit their own bound.
(push)
(assert (> copied-files bound))
(check-sat)
(pop)

; One extra file always exceeds the admitted population.
(push)
(assert (= observed-count (+ copied-files 1)))
(assert (<= observed-count bound))
(check-sat)
(pop)
