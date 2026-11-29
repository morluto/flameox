; Per-slice SQL MIN and MAX ignore NULL. For any candidate byte count, the
; projected value must equal it iff there is at least one observation and
; every observed integer equals that candidate.
(set-logic QF_LIA)
(declare-const candidate Int)
(define-fun reports ((seen Bool) (lo Int) (hi Int)) Bool
  (and seen (= lo hi) (= lo candidate)))
(declare-const seen Bool)
(declare-const lo Int)
(declare-const hi Int)
(assert (=> seen (<= lo hi)))

; No rows yet. The sentinels for the empty extrema are immaterial.
(push)
(assert (reports false lo hi))
(check-sat)
(pop)

; Add one argument. A missing or nonnumeric allocation has present=false.
(declare-const present Bool)
(declare-const amount Int)
(define-fun next-seen () Bool (or seen present))
(define-fun next-lo () Int
  (ite (and present (or (not seen) (< amount lo))) amount lo))
(define-fun next-hi () Int
  (ite (and present (or (not seen) (> amount hi))) amount hi))
(define-fun all-agree () Bool
  (and next-seen (or (not seen) (reports seen lo hi))
       (or (not present) (= amount candidate))))
(assert (or (and next-seen (> next-lo next-hi))
            (distinct (reports next-seen next-lo next-hi) all-agree)))
(check-sat)
