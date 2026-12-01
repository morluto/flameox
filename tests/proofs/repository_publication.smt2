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

; The live analysis retains the exact publication identity after final sync fails.
(declare-const active_analysis Bool)
(declare-const initial_evidence_sync_failed Bool)
(declare-const input_available Bool)
(declare-const matches_episode Bool)
(define-fun pending () Bool
  (and active_analysis previously_visible initial_evidence_sync_failed))
(define-fun can_resume () Bool (and pending success matches_episode))
(define-fun old_can_resume () Bool (and input_available can_resume))

; Rebuilding from the original input cannot succeed if the source disappeared.
(push 1)
(assert (and can_resume (not input_available) (not old_can_resume)))
(check-sat)
(pop 1)

; The live handoff can complete with a matching verified entry and a successful sync.
(push 1)
(assert (and pending verified synced_now matches_episode (not input_available) (not can_resume)))
(check-sat)
(pop 1)

; The pending episode cannot adopt a bundle with another identity.
(push 1)
(assert (and can_resume (not matches_episode)))
(check-sat)
(pop 1)
