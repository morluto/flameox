; The native timestamp is an integer number of nanoseconds. Arrow's fine read
; yields its signed low 64 bits and its coarse read yields whole seconds.
(set-logic QF_LIA)
(declare-const native Int)
(define-fun half () Int 9223372036854775808)
(define-fun fine () Int (- (mod (+ native half) 18446744073709551616) half))
(define-fun representable () Bool (and (<= (- half) native) (< native half)))
(define-fun same-second () Bool (= (div fine 1000000000) (div native 1000000000)))
(assert (distinct representable same-second))
(check-sat)
