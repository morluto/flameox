; One coordinate of RequestLimits.lowered_against. Integer byte/row counts
; and every finite floating-point duration embed in the ordered reals.
(set-logic QF_LRA)
(declare-const ceiling Real)
(declare-const requested Real)
(declare-const supplied Bool)
(define-fun excessive () Bool (and supplied (> requested ceiling)))
(define-fun patched () Real (ite excessive ceiling requested))
(define-fun effective () Real (ite supplied patched ceiling))
(assert (or (> effective ceiling)
            (and (not supplied) (distinct effective ceiling))
            (and supplied (<= requested ceiling) (distinct effective requested))
            (and excessive (distinct effective ceiling))))
(check-sat)
