(set-logic QF_UFDT)
(declare-datatypes ((Decoder 0)) (((absent) (inherited) (detached))))
(declare-datatypes ((Outcome 0)) (((stopped) (alive))))
(declare-const decoder-started Bool)
(declare-const sampled-before-crash Bool)

(define-fun launch ((inherit-group Bool)) Decoder
  (ite decoder-started (ite inherit-group inherited detached) absent))

; After the worker exits, reparented processes are no longer its
; observable children. Cleanup still has the group's identity and
; the identities it recorded while the worker was running.
(define-fun settle ((decoder Decoder) (observed Bool)) Outcome
  (ite (or (= decoder absent) (= decoder inherited) observed) stopped alive))

; A detached Trace Processor may be reparented before the first sample.
(push)
(assert (= (settle (launch false) sampled-before-crash) alive))
(check-sat)
(pop)

; Group cleanup covers started children without a sample after a crash.
(push)
(assert (not sampled-before-crash))
(assert (= (settle (launch true) sampled-before-crash) alive))
(check-sat)
(pop)

; For either sampling history, no decoder survives settlement.
(assert (= (settle (launch true) sampled-before-crash) alive))
(check-sat)
