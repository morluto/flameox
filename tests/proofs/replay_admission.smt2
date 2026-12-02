(set-logic QF_LIA)
(declare-const manifest_valid Bool)
(declare-const source_count Int)
(declare-const within_budgets Bool)
(declare-const selected_payloads_valid Bool)
(declare-const other_evidence_valid Bool)

(define-fun complete_handoff () Bool (and (<= 1 source_count) (<= source_count 32)))
(define-fun admitted () Bool (and manifest_valid complete_handoff within_budgets))
(define-fun replay () Bool (and admitted selected_payloads_valid))
(define-fun inspect () Bool (and manifest_valid selected_payloads_valid other_evidence_valid))
(define-fun old_replay () Bool (and replay inspect))

; A damaged derived result or unused payload previously blocked valid replay.
(push)
(assert (and replay (not other_evidence_valid) (not old_replay)))
(check-sat)
(pop)

(push)
(assert (and admitted (or (not manifest_valid) (not complete_handoff) (not within_budgets))))
(check-sat)
(pop)

(push)
(assert (and replay (not selected_payloads_valid)))
(check-sat)
(pop)

(push)
(assert (and inspect (not other_evidence_valid)))
(check-sat)
(pop)
