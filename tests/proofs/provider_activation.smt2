(set-logic QF_UFDT)

(declare-datatypes ((Reading 0)) (((compatible) (unusable) (incompatible))))
(declare-const first Reading)
(declare-const second Reading)

; A requirement scan keeps uncertainty and stops only on a known conflict.
(define-fun accumulate ((prior Reading) (found Reading)) Reading
  (ite (or (= prior incompatible) (= found incompatible)) incompatible
       (ite (or (= prior unusable) (= found unusable)) unusable compatible)))

(push)
(assert (distinct (accumulate (accumulate compatible first) second)
                  (accumulate (accumulate compatible second) first)))
(check-sat)
(pop)

(push)
(assert (= second incompatible))
(assert (distinct (accumulate (accumulate compatible first) second) incompatible))
(check-sat)
(pop)
