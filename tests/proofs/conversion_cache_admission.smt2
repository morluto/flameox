(set-logic QF_LIA)

; Byte accounting for perf after other scratch has settled. The source copy
; is removed before the accepted conversion is retained.
(declare-const other Int)
(declare-const source Int)
(declare-const output Int)
(declare-const budget Int)
(declare-const ceiling Int)
(assert (and (>= other 0) (> source 0) (> output 0) (<= output budget)))
(define-fun warm_fits () Bool (<= (+ other output output) ceiling))
(define-fun cold_fits () Bool (<= (+ other source budget) ceiling))
(define-fun previously_accepted () Bool warm_fits)
(define-fun accepted () Bool (or warm_fits cold_fits))
(define-fun projected_peak () Int
  (ite warm_fits (+ other output output) (+ other source output)))

; A cached output and its copy can require more room than a cold conversion.
(push)
(assert (= source 14))
(assert (= output 1200))
(assert (= budget output))
(assert (= other 0))
(assert (= ceiling 2399))
(assert (and cold_fits (not previously_accepted)))
(check-sat)
(pop)

; A feasible cold conversion remains feasible if the warm copy cannot fit.
(push)
(assert cold_fits)
(assert (not accepted))
(check-sat)
(pop)

; Both accepted paths stay within the byte ceiling.
(push)
(assert accepted)
(assert (> projected_peak ceiling))
(check-sat)
(pop)
