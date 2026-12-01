; A finite host (seconds) or device (milliseconds) reading can overflow in
; nanoseconds. The largest finite binary64 value is a witness for each scale.
(set-logic QF_FP)
(define-fun largest-finite () Float64
  (fp #b0 #b11111111110 #xfffffffffffff))
(define-fun host-scale () Float64 ((_ to_fp 11 53) RNE 1000000000.0))
(define-fun event-scale () Float64 ((_ to_fp 11 53) RNE 1000000.0))

(push)
(assert (not (fp.isInfinite (fp.mul RNE largest-finite host-scale))))
(check-sat)
(pop)

(push)
(assert (not (fp.isInfinite (fp.mul RNE largest-finite event-scale))))
(check-sat)
(pop)

; Model the accepted nanosecond value after scaling. Its rounded integral
; value is representable as a Python integer of unbounded precision.
(declare-const scaled Float64)
(define-fun rounded () Float64 (fp.roundToIntegral RNE scaled))
(push)
(assert (and (not (fp.isNaN scaled)) (not (fp.isInfinite scaled))))
(assert (or (fp.isNaN rounded) (fp.isInfinite rounded)))
(check-sat)
(pop)
