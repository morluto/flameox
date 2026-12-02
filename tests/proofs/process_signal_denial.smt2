(set-logic ALL)
(declare-datatype GroupSignal ((absent) (delivered) (denied)))
(declare-datatype Receipt ((primary) (permission-error)))
(declare-const force-signal GroupSignal)
(declare-const root-reaped Bool)
(declare-const descendants-settled Bool)
(declare-const group-verified Bool)

; An earlier limit failure is being finalized. Throwing on denial loses it.
(define-fun old-receipt () Receipt
  (ite (= force-signal denied) permission-error primary))
(define-fun receipt () Receipt primary)
(define-fun cleanup-complete () Bool
  (and root-reaped descendants-settled (or (= force-signal absent) group-verified)))

(push)
(assert (= force-signal denied))
(assert (distinct old-receipt primary))
(check-sat)
(pop)

(push)
(assert (distinct receipt primary))
(check-sat)
(pop)

(push)
(assert cleanup-complete)
(assert (or (not root-reaped)
            (not descendants-settled)
            (and (distinct force-signal absent) (not group-verified))))
(check-sat)
(pop)

; The root fallback and later verification can establish settlement.
(push)
(assert (= force-signal denied))
(assert cleanup-complete)
(check-sat)
(pop)

(declare-const launch-identity-matches Bool)
(define-fun old-root-signal () Bool (= force-signal denied))
(define-fun root-signal () Bool (and old-root-signal launch-identity-matches))

; Reacquiring a root by PID would admit a different identity.
(push)
(assert (not launch-identity-matches))
(assert old-root-signal)
(check-sat)
(pop)

(push)
(assert (not launch-identity-matches))
(assert root-signal)
(check-sat)
(pop)
