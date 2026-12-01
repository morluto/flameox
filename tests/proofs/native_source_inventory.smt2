(set-logic QF_LIA)
(declare-const directory Bool)
(declare-const inventory_length Int)
(declare-const old_recorded_count Int)
(declare-const observed_count Int)

(assert (and (<= 0 inventory_length) (<= 0 old_recorded_count) (<= 0 observed_count)))
(define-fun file_budget () Int (ite directory inventory_length 1))
(define-fun admitted () Bool (<= observed_count file_budget))

; Two independent directory counts can diverge while remaining nonnegative.
(push)
(assert (and directory (distinct old_recorded_count inventory_length)))
(check-sat)
(pop)

(push)
(assert (and directory admitted (> observed_count inventory_length)))
(check-sat)
(pop)

(push)
(assert (and directory (= inventory_length 0) admitted (> observed_count 0)))
(check-sat)
(pop)

(push)
(assert (and (not directory) (distinct file_budget 1)))
(check-sat)
(pop)
