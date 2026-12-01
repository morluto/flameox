(set-logic QF_LIA)
(declare-const missing Int)
(declare-const rejected Int)
(declare-const zero_exit Bool)
(declare-const process_failure Bool)

; A format-4 writer declares zero or one native root per execution.
(define-fun old_shape () Bool (and (<= 0 missing) (<= 0 rejected)))
(define-fun saved_shape () Bool (and old_shape (<= (+ missing rejected) 1)))
(define-fun missing_verdict () Bool
  (and (not process_failure) zero_exit (= missing 1) (= rejected 0)))
(define-fun rejected_verdict () Bool
  (and (not process_failure) (= missing 0) (= rejected 1)))

(push)
(assert (and old_shape (> missing 0) (> rejected 0)))
(check-sat)
(pop)

(push)
(assert (and saved_shape (> (+ missing rejected) 1)))
(check-sat)
(pop)

(push)
(assert (and saved_shape missing_verdict rejected_verdict))
(check-sat)
(pop)

(push)
(assert (and saved_shape (= rejected 1) (not process_failure) (not rejected_verdict)))
(check-sat)
(pop)
