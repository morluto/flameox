; Each query searches for a counterexample over arbitrary mathematical integers.
; Pair these formulas with the executable properties listed in docs/regression-properties.md.
(set-logic QF_LIA)
(define-fun smaller ((a Int) (b Int)) Int (ite (< a b) a b))
(define-fun positive-part ((a Int)) Int (ite (> a 0) a 0))

; Shifting the origin of a paired wall-time measurement preserves the signed difference.
(declare-const baseline Int)
(declare-const candidate Int)
(declare-const origin Int)
(push 1)
(assert (distinct (- candidate baseline) (- (+ candidate origin) (+ baseline origin))))
(check-sat)
(pop 1)

; A diagnostic prefix with prior length min(seen, limit) grows by exactly the retained chunk.
(declare-const seen Int)
(declare-const limit Int)
(declare-const chunk Int)
(assert (>= seen 0))
(assert (>= limit 0))
(assert (>= chunk 0))
(define-fun retained-chunk () Int (smaller chunk (positive-part (- limit seen))))
(push 1)
(assert (distinct (+ (smaller seen limit) retained-chunk) (smaller (+ seen chunk) limit)))
(check-sat)
(pop 1)

; With an exact shared budget, accepting two chunks retains the same total for any partition.
; The computation applies up to exhaustion, where the broker reports an output-limit failure.
(declare-const second Int)
(assert (>= second 0))
(define-fun first-take () Int (smaller chunk limit))
(define-fun remaining () Int (- limit first-take))
(push 1)
(assert (or (< remaining 0)
            (distinct (+ first-take (smaller second remaining)) (smaller (+ chunk second) limit))))
(check-sat)
(pop 1)
