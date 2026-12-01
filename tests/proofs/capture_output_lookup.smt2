(set-logic ALL)
(declare-datatype Observation ((absent) (io_failure) (file) (directory) (unsupported)))
(declare-datatype Receipt ((missing) (rejected_io) (candidate) (rejected_type)))
(declare-const observed Observation)

(define-fun old_receipt () Receipt
  (ite (or (= observed absent) (= observed io_failure)) missing
    (ite (= observed unsupported) rejected_type candidate)))
(define-fun receipt () Receipt
  (ite (= observed absent) missing
    (ite (= observed io_failure) rejected_io
      (ite (= observed unsupported) rejected_type candidate))))

(push)
(assert (and (= observed io_failure) (= old_receipt missing)))
(check-sat)
(pop)

(push)
(assert (and (= receipt missing) (distinct observed absent)))
(check-sat)
(pop)

(push)
(assert (and (= observed io_failure) (distinct receipt rejected_io)))
(check-sat)
(pop)

(push)
(assert (and (= receipt candidate) (distinct observed file) (distinct observed directory)))
(check-sat)
(pop)
