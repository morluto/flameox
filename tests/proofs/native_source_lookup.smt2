(set-logic ALL)
(declare-datatype Lookup ((regular) (directory) (special) (absent) (io_error)))
(declare-datatype Outcome ((admitted) (invalid_kind) (changed) (unreadable)))
(declare-const lookup Lookup)
(define-fun observed () Outcome
  (ite (or (= lookup regular) (= lookup directory)) admitted
    (ite (= lookup special) invalid_kind (ite (= lookup absent) changed unreadable))))
(define-fun old_predicate () Outcome
  (ite (or (= lookup regular) (= lookup directory)) admitted invalid_kind))

(push)
(assert (and (= lookup io_error) (= old_predicate invalid_kind)))
(check-sat)
(pop)

(push)
(assert (and (= lookup io_error) (distinct observed unreadable)))
(check-sat)
(pop)

(push)
(assert (and (= observed changed) (distinct lookup absent)))
(check-sat)
(pop)

(push)
(assert (and (= observed admitted) (distinct lookup regular) (distinct lookup directory)))
(check-sat)
(pop)
