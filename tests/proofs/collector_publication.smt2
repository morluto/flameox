; The verification snapshot either still owns the thread or has returned its result.
(set-logic QF_UF)
(declare-const thread_settled Bool)
(declare-const task_cancelled Bool)
(declare-const scope_cancelled Bool)
(declare-const matching_identity Bool)
(define-fun cancelled () Bool (or task_cancelled scope_cancelled))
(define-fun old_close_allowed () Bool (or task_cancelled thread_settled))
(define-fun old_commit () Bool
  (and thread_settled matching_identity (not task_cancelled)))
(define-fun close_allowed () Bool thread_settled)
(define-fun commit () Bool
  (and thread_settled matching_identity (not cancelled)))

; Raw caller cancellation used to release scratch before the thread returned.
(push 1)
(assert (and task_cancelled (not thread_settled) old_close_allowed))
(check-sat)
(pop 1)

; Scope cancellation could be hidden by a successful shielded thread wait.
(push 1)
(assert (and scope_cancelled old_commit))
(check-sat)
(pop 1)

; A running verification blocks closing even when its caller is cancelled.
(push 1)
(assert (and cancelled (not thread_settled) close_allowed))
(check-sat)
(pop 1)

; A cancelled preparation cannot commit its result.
(push 1)
(assert (and cancelled commit))
(check-sat)
(pop 1)

; A settled, matching verification can otherwise commit.
(push 1)
(assert (and thread_settled matching_identity (not cancelled) (not commit)))
(check-sat)
(pop 1)
