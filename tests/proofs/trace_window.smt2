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
; OTLP start/end predicate for spans with valid timestamps.
(assert (distinct matches
  (and (< s hi) (or (> (+ s d) lo) (and (= d 0) (= s lo))))))
(check-sat)
