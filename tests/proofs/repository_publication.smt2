; A preservation attempt needs a verified entry and a completed directory sync.
; The initial state may already contain a visible entry from a failed writer.
(set-logic QF_UF)
(declare-const previously_visible Bool)
(declare-const installed_now Bool)
(declare-const verified Bool)
(declare-const synced_now Bool)
(define-fun visible () Bool (or previously_visible installed_now))
(define-fun old_success () Bool
  (and visible verified (or previously_visible synced_now)))
(define-fun success () Bool (and visible verified synced_now))

; The old reuse path accepted the visible result of a failed sync.
(push 1)
(assert (and previously_visible old_success (not synced_now)))
(check-sat)
(pop 1)

; A missing or invalid entry cannot be committed.
(push 1)
(assert (and success (or (not visible) (not verified))))
(check-sat)
(pop 1)

; A failed sync prevents success even if the entry was reused.
(push 1)
(assert (and previously_visible success (not synced_now)))
(check-sat)
(pop 1)

; Once a visible, verified entry can sync, reuse can finish without installing it again.
(push 1)
(assert (and previously_visible verified synced_now (not installed_now) (not success)))
(check-sat)
(pop 1)
