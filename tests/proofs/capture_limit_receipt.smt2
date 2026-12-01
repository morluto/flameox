; The model groups the three byte-valued limits, which share a failure code.
; This checks receipt coherence, including unavailable samples and measured zero.
(set-logic ALL)
(declare-datatype Kind ((timeout) (byte_limit) (file_limit) (storage_reserve)))
(declare-datatype Unit ((seconds) (bytes) (files) (bytes_free)))
(declare-datatype Failure ((none) (execution_timeout) (limit_exceeded) (other)))
(declare-const kind Kind)
(declare-const unit Unit)
(declare-const failure Failure)
(declare-const configured Real)
(declare-const observed Real)
(declare-const has_observation Bool)
(declare-const observation_available Bool)
(define-fun expected_failure () Failure
  (ite (= kind timeout) execution_timeout limit_exceeded))
(define-fun expected_unit () Unit
  (ite (= kind timeout) seconds
    (ite (= kind file_limit) files
      (ite (= kind storage_reserve) bytes_free bytes))))
(define-fun old_accepts () Bool
  (and (distinct failure none) (= has_observation observation_available)))
(define-fun accepts () Bool
  (and (= failure expected_failure) (= unit expected_unit) (> configured 0)
       (= has_observation observation_available) (=> has_observation (>= observed 0))))

(push 1)
(assert (and (= kind timeout) (= failure limit_exceeded) old_accepts))
(check-sat)
(pop 1)

(push 1)
(assert (and (= kind byte_limit) (= unit seconds) old_accepts))
(check-sat)
(pop 1)

(push 1)
(assert (and accepts (or (distinct failure expected_failure) (distinct unit expected_unit))))
(check-sat)
(pop 1)

(push 1)
(assert (and accepts (or (<= configured 0) (and has_observation (< observed 0)))))
(check-sat)
(pop 1)

(push 1)
(assert (and (= failure expected_failure) (= unit expected_unit) (> configured 0)
             (= has_observation observation_available) (= observed 0) (not accepts)))
(check-sat)
(pop 1)
