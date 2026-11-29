; For a nonempty half-open integer window, an instant is a point and a
; positive-duration slice contains every integer tick from its start to end-1.
(set-logic LIA)
(declare-const s Int)
(declare-const d Int)
(declare-const lo Int)
(declare-const hi Int)
(assert (and (>= d 0) (< lo hi)))
(define-fun matches () Bool
  (exists ((t Int))
    (and (<= lo t) (< t hi)
         (ite (= d 0) (= t s) (and (<= s t) (< t (+ s d)))))))
; Perfetto ts/duration predicate.
(push)
(assert (distinct matches (and (< s hi) (or (>= s lo) (> (+ s d) lo)))))
(check-sat)
(pop)
; Admission to the OTLP predicate also requires native start and end timestamps.
(reset)
(set-logic LIA)
(declare-const s Int)
(declare-const e Int)
(declare-const lo Int)
(declare-const hi Int)
(assert (and (>= s 0) (>= e 0) (<= 0 lo) (< lo hi)))
(define-fun valid () Bool (and (> s 0) (>= e s)))
(define-fun overlaps () Bool
  (exists ((t Int))
    (and valid (<= lo t) (< t hi)
         (ite (= e s) (= t s) (and (<= s t) (< t e))))))
(assert (distinct overlaps
  (and valid (< s hi) (or (> e lo) (and (= e s) (= s lo))))))
(check-sat)
