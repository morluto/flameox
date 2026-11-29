(set-logic QF_DT)
(declare-datatypes ((Sample 0)) (((measured) (read-failed) (file-limit))))
(declare-const baseline Sample)
(declare-const enforce-growth Bool)
(declare-const top-level-root Bool)
(define-fun blocks-admission () Bool
  (and enforce-growth top-level-root (distinct baseline measured)))
(define-fun launch-before-policy-check () Bool true)
(define-fun launch-after-policy-check () Bool (not blocks-admission))

; Launching before the policy check creates a process with no usable baseline.
(push)
(assert blocks-admission)
(assert launch-before-policy-check)
(check-sat)
(pop)

(push)
(assert blocks-admission)
(assert launch-after-policy-check)
(check-sat)
(pop)

; Monitoring-only baselines and overlapping child roots do not govern admission.
(push)
(assert (or (not enforce-growth) (not top-level-root)))
(assert (not launch-after-policy-check))
(check-sat)
(pop)
