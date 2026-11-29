; The reader consumed its admitted extent and the digest of that extent agrees.
; A failed EOF probe consumes one extra byte if any is present.
(set-logic ALL)
(declare-datatypes () ((ReadState Reading Verified Rejected)))
(declare-const trailing Int)
(declare-const retry-trailing Int)
(declare-const retry-digest-ok Bool)

(define-fun after-probe ((bytes Int)) Int (ite (> bytes 0) (- bytes 1) bytes))
(define-fun verified-probe ((bytes Int) (digest-ok Bool)) Bool
  (and (= bytes 0) digest-ok))
(define-fun next-state ((prior ReadState) (bytes Int) (digest-ok Bool)) ReadState
  (ite (= prior Reading)
      (ite (verified-probe bytes digest-ok) Verified Rejected)
      prior))

; The old reader rejected this first probe yet could verify on retry.
(push)
(assert (> trailing 0))
(assert (verified-probe (after-probe trailing) true))
(check-sat)
(pop)

; Once the reader sees a trailer, no retry can produce a verified sequence.
(push)
(assert (> trailing 0))
(assert (= (next-state (next-state Reading trailing true) retry-trailing retry-digest-ok)
           Verified))
(check-sat)
(pop)

; A digest rejection remains terminal even if the next probe would otherwise pass.
(push)
(assert (distinct (next-state (next-state Reading 0 false) 0 true) Rejected))
(check-sat)
(pop)

; If decoding stopped before EOF, there is a possible invalid input for
; which reporting the provisional decoder error would hide failed admission.
(declare-const decoder-rejected-prefix Bool)
(declare-const digest-ok Bool)
(define-fun admit-decode-failure () Bool
  (and decoder-rejected-prefix (= (next-state Reading 0 digest-ok) Verified)))

(push)
(assert decoder-rejected-prefix)
(assert (not digest-ok))
(check-sat)
(pop)

(push)
(assert admit-decode-failure)
(assert (not digest-ok))
(check-sat)
(pop)
