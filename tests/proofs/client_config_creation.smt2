(set-logic QF_UF)

(declare-const exists-at-publication Bool)
(define-fun creates () Bool (not exists-at-publication))

; The filesystem checks presence at publication, after any competing creation.
(push)
(assert exists-at-publication)
(assert creates)
(check-sat)
(pop)

(push)
(assert (not exists-at-publication))
(assert (not creates))
(check-sat)
(pop)
