; Directory admission and the no-follow lookup are distinct observations.
; A missing destination entry allows creation only after resolving its parent.
(set-logic QF_DT)
(declare-datatypes () ((Parent directory invalid parent_unavailable)
                       (Entry absent present entry_unavailable)))
(declare-const parent Parent)
(declare-const entry Entry)
(define-fun old_launch () Bool (and (= parent directory) (not (= entry present))))
(define-fun old_invalid () Bool (not (= parent directory)))
(define-fun create () Bool (and (= parent directory) (= entry absent)))
(define-fun reuse () Bool (and (= parent directory) (= entry present)))
(define-fun unavailable () Bool
  (or (= parent parent_unavailable) (and (= parent directory) (= entry entry_unavailable))))

; A boolean existence check admitted an outage as a new destination.
(push 1)
(assert (and (= entry entry_unavailable) old_launch))
(check-sat)
(pop 1)

; Collapsing the parent lookup error into invalid input concealed an outage.
(push 1)
(assert (and old_invalid (= parent parent_unavailable)))
(check-sat)
(pop 1)

; Neither creation nor reuse can proceed on an unavailable lookup.
(push 1)
(assert (and unavailable (or create reuse)))
(check-sat)
(pop 1)

; A retry targets exactly one of the two admitted entry states.
(push 1)
(assert (and create reuse))
(check-sat)
(pop 1)

; A resolved parent and a definite entry state always admit one action.
(push 1)
(assert (and (= parent directory) (not unavailable) (not (or create reuse))))
(check-sat)
(pop 1)
