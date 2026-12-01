; Model a rename that preserves the original directory and stage, while the
; pathname may resolve to a different directory. A recreated path can expose
; the same destination bytes or the same absence as the staged plan.
(set-logic QF_UF)
(declare-sort Directory 0)
(declare-const locked Directory)
(declare-const at-check Directory)
(declare-const at-commit Directory)
(declare-const at-cleanup Directory)
(declare-const same-bytes Bool)

(define-fun allowed-to-commit () Bool
  (and same-bytes (= at-check locked)))
(define-fun stage-remains ((cleanup Directory)) Bool
  (distinct cleanup locked))

; A byte check alone can pass at a different directory and fail to remove the stage.
(push)
(assert same-bytes)
(assert (distinct at-check locked))
(assert (= at-cleanup at-check))
(assert (stage-remains at-cleanup))
(check-sat)
(pop)

; The directory check rules out proceeding with a detected replacement.
(push)
(assert allowed-to-commit)
(assert (distinct at-check locked))
(check-sat)
(pop)

; An aborted publication unlinks relative to its original directory.
(push)
(assert (stage-remains locked))
(check-sat)
(pop)

; A change after the final check redirects a pathname lookup.
(push)
(assert allowed-to-commit)
(assert (distinct at-commit locked))
(check-sat)
(pop)

; A descriptor-relative commit targets the locked directory even then.
(push)
(assert allowed-to-commit)
(assert (distinct at-commit locked))
(declare-const committed-in Directory)
(assert (= committed-in locked))
(assert (= committed-in at-commit))
(check-sat)
(pop)
