; An exclusive flock belongs to the open file description. Fork initially
; gives the parent and child descriptor references to that same description.
; Closing either reference alone releases the lock only if the other is closed.
(set-logic QF_UF)
(declare-const parent-open Bool)
(declare-const child-inherited-open Bool)
(define-fun lock-available () Bool
  (and (not parent-open) (not child-inherited-open)))

; Closing the parent's descriptor leaves the old implementation blocked.
(push)
(assert (not parent-open))
(assert child-inherited-open)
(assert (not lock-available))
(check-sat)
(pop)

; Closing the child's copy allows it to acquire the lock after the parent closes.
(push)
(assert (not parent-open))
(assert (not child-inherited-open))
(assert (not lock-available))
(check-sat)
(pop)

; The child still cannot acquire the lock while the original writer holds it.
(push)
(assert parent-open)
(assert (not child-inherited-open))
(assert lock-available)
(check-sat)
(pop)
