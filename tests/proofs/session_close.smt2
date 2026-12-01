; Close invalidates active requests after acquiring exclusive session ownership.
; A cleanup return and the final observation of its scratch entry are distinct.
(set-logic QF_DT)
(declare-datatypes () ((Session active closing closed) (Observation absent present unavailable)))
(declare-const state Session)
(declare-const busy Bool)
(declare-const cleanup_returned Bool)
(declare-const scratch Observation)
(define-fun blocked () Bool (or (= state closed) busy))
(define-fun old_next () Session
  (ite blocked state (ite cleanup_returned closed closing)))
(define-fun next () Session
  (ite blocked state (ite (and cleanup_returned (= scratch absent)) closed closing)))

; Cleanup could return without removing scratch when its status lookup failed.
(push 1)
(assert (and (= state closing) (not busy) (= scratch present) (= old_next closed)))
(check-sat)
(pop 1)

; A new closed state requires verified absence, not mere cleanup return.
(push 1)
(assert (and (not (= state closed)) (= next closed) (not (= scratch absent))))
(check-sat)
(pop 1)

; Close never reopens a closing or closed session.
(push 1)
(assert (and (not (= state active)) (= next active)))
(check-sat)
(pop 1)

; An active owner prevents a close transition.
(push 1)
(assert (and busy (not (= state next))))
(check-sat)
(pop 1)

; A successful retry completes close after verified removal.
(push 1)
(assert (and (= state closing) (not busy) cleanup_returned (= scratch absent)
             (not (= next closed))))
(check-sat)
(pop 1)
