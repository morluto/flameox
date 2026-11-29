; Each query searches for a counterexample over arbitrary mathematical integers.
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

; During setup, support bytes are written before the provider consumes its output budget.
; After setup, only provider output above its budget may increase the scratch commitment.
(declare-const support-size Int)
(declare-const support-written Int)
(declare-const output-limit Int)
(declare-const output-written Int)
(assert (and (>= support-size 0) (>= support-written 0) (<= support-written support-size)
             (>= output-limit 0) (>= output-written 0)))
(assert (=> (> output-written 0) (= support-written support-size)))
(define-fun reserved () Int (+ support-size output-limit))
(define-fun allocated () Int (+ support-written output-written))
(define-fun committed () Int (+ allocated (positive-part (- reserved allocated))))
(push 1)
(assert (distinct committed (+ reserved (positive-part (- output-written output-limit)))))
(check-sat)
(pop 1)
