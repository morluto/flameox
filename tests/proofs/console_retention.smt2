; Model one workload or oracle stream pair at its canonical source roles.
(set-logic QF_UF)
(declare-const stdout_exists Bool)
(declare-const stderr_exists Bool)
(declare-const has_receipt Bool)
(declare-const files_match_receipt Bool)
(define-fun has_stream () Bool (or stdout_exists stderr_exists))
(define-fun valid_pair () Bool (and stdout_exists stderr_exists files_match_receipt))
(define-fun old_accepts () Bool (=> has_receipt valid_pair))
(define-fun accepts () Bool (and old_accepts (=> has_stream has_receipt)))

; A missing receipt previously bypassed validation even when files existed.
(push 1)
(assert (and old_accepts has_stream (not has_receipt)))
(check-sat)
(pop 1)

; Retained console roles always have a full stream receipt.
(push 1)
(assert (and accepts has_stream (not has_receipt)))
(check-sat)
(pop 1)

; Present receipts bind both files and their observed sizes.
(push 1)
(assert (and accepts has_receipt (not valid_pair)))
(check-sat)
(pop 1)

; Diagnostic or unavailable streams can carry no full files.
(push 1)
(assert (and (not has_stream) (not has_receipt) (not accepts)))
(check-sat)
(pop 1)

(declare-const recorded_execution Bool)
(define-fun validates_known_executions () Bool (=> recorded_execution accepts))
(define-fun validates_inventory () Bool
  (and validates_known_executions (=> has_stream recorded_execution)))

; Checking only the listed executions can miss a console role outside the schedule.
(push 1)
(assert (and has_stream (not recorded_execution) validates_known_executions))
(check-sat)
(pop 1)

(push 1)
(assert (and validates_inventory has_stream (not recorded_execution)))
(check-sat)
(pop 1)
