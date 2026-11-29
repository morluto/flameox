; During cancellation, a reserved capture queues cleanup at the state lock.
; Each step assumes state-bound cleanup releases the reservation when admitted.
(set-logic QF_UF)
(declare-const reserved Bool)
(declare-const state_lock_available Bool)
(declare-const cancelled_again Bool)
(define-fun released () Bool (and reserved state_lock_available))
(define-fun reservation_after () Bool (and reserved (not released)))
(define-fun completed () Bool (not reservation_after))
(define-fun old_completed () Bool (or cancelled_again completed))

; A repeated cancellation could previously abandon the queued cleanup.
(push 1)
(assert (and reserved (not state_lock_available) cancelled_again
             old_completed reservation_after))
(check-sat)
(pop 1)

; Completion implies that the reservation is no longer live.
(push 1)
(assert (and completed reservation_after))
(check-sat)
(pop 1)

; Cancellation cannot finish a capture whose reservation still needs the lock.
(push 1)
(assert (and reserved cancelled_again (not state_lock_available) completed))
(check-sat)
(pop 1)

; Once cleanup can use the lock, it releases the reservation regardless of cancellation.
(push 1)
(assert (and reserved state_lock_available (not completed)))
(check-sat)
(pop 1)
