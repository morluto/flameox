(set-logic ALL)
(declare-datatype Observation ((valid) (invalid-component) (absent-evidence) (unavailable)))
(declare-datatype Outcome ((verified) (corrupt) (missing) (io-failure) (untyped)))
(declare-const observed Observation)
(declare-const inventory-check Bool)

(define-fun outcome () Outcome
  (ite (= observed valid) verified
    (ite (= observed invalid-component) corrupt
      (ite (= observed absent-evidence) missing io-failure))))
(define-fun old-outcome () Outcome
  (ite (= observed unavailable) (ite inventory-check untyped corrupt) outcome))

(push)
(assert (= observed unavailable))
(assert (= old-outcome corrupt))
(check-sat)
(pop)

(push)
(assert (= observed unavailable))
(assert (= old-outcome untyped))
(check-sat)
(pop)

(push)
(assert (= observed unavailable))
(assert (distinct outcome io-failure))
(check-sat)
(pop)

(push)
(assert (or (and (= observed invalid-component) (distinct outcome corrupt))
            (and (= observed absent-evidence) (distinct outcome missing))))
(check-sat)
(pop)
