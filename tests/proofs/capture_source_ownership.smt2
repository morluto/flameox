(set-logic QF_UF)
(declare-const has_source Bool)
(declare-const owner_exists Bool)
(declare-const producer_matches Bool)
(declare-const source_is_console Bool)
(declare-const missing_native Bool)
(declare-const rejected_native Bool)

(define-fun native_failed () Bool (or missing_native rejected_native))
(define-fun valid_source () Bool
  (=> has_source (and owner_exists producer_matches
                      (or source_is_console (not native_failed)))))

; A source with no per-execution checks can contradict a native failure.
(push)
(assert (and has_source owner_exists producer_matches (not source_is_console) missing_native))
(check-sat)
(pop)

(push)
(assert (and valid_source has_source (or (not owner_exists) (not producer_matches))))
(check-sat)
(pop)

(push)
(assert (and valid_source has_source (not source_is_console) native_failed))
(check-sat)
(pop)

(push)
(assert (and has_source owner_exists producer_matches source_is_console native_failed
             (not valid_source)))
(check-sat)
(pop)
