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

; An active reservation prevents shutdown from taking scratch ownership.
(declare-const session_active Bool)
(declare-const caller_cancelled Bool)
(assert (=> reserved session_active))
(define-fun old_cleanup_rejects () Bool (not session_active))
(define-fun perform_capture_cleanup () Bool session_active)
(define-fun cleanup_rejects () Bool (and perform_capture_cleanup (not session_active)))

; Closing could overwrite cancellation when capture admission never ran.
(push 1)
(assert (and caller_cancelled (not reserved) old_cleanup_rejects))
(check-sat)
(pop 1)

; The locked cleanup selection leaves the cancellation intact.
(push 1)
(assert (and caller_cancelled (not session_active) cleanup_rejects))
(check-sat)
(pop 1)

; Cleanup is still selected for every reserved capture.
(push 1)
(assert (and reserved (not perform_capture_cleanup)))
(check-sat)
(pop 1)
