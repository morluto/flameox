; Model exception identity through nested cleanup scopes.
(set-logic QF_DT)
(declare-datatypes () ((Failure none workload phase_close export_close)))
(declare-const body_failed Bool)
(declare-const phase_failed Bool)
(declare-const export_failed Bool)
(define-fun prefer-primary ((active Failure) (new Failure)) Failure
  (ite (= active none) new active))
(define-fun body () Failure (ite body_failed workload none))
(define-fun phase_error () Failure (ite phase_failed phase_close none))
(define-fun export_error () Failure (ite export_failed export_close none))
(define-fun old_phase () Failure (prefer-primary phase_error body))
(define-fun outer () Failure (prefer-primary (prefer-primary body phase_error) export_error))

; The former phase cleanup replaced an active workload failure.
(push 1)
(assert (and body_failed phase_failed (not (= old_phase workload))))
(check-sat)
(pop 1)

; The primary failure survives every combination of cleanup results.
(push 1)
(assert (and body_failed (not (= outer workload))))
(check-sat)
(pop 1)

; The first cleanup failure is still visible after a successful workload.
(push 1)
(assert (and (not body_failed) (or phase_failed export_failed)
             (not (= outer (ite phase_failed phase_close export_close)))))
(check-sat)
(pop 1)

; A completely successful body and cleanup return without error.
(push 1)
(assert (and (not body_failed) (not phase_failed) (not export_failed)
             (not (= outer none))))
(check-sat)
(pop 1)
