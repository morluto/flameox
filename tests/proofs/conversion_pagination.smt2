(set-logic QF_UF)
(declare-sort Fingerprint 0)
(declare-const first-request Fingerprint)
(declare-const next-request Fingerprint)
(declare-const first-projection Fingerprint)
(declare-const next-projection Fingerprint)
(declare-const cached-cursor Fingerprint)
(declare-const cached-projection Fingerprint)

; An identical request and native input can yield a different projection.
(assert (= first-request next-request))
(push)
(assert (distinct first-projection next-projection))
(check-sat)
(pop)

; A cold continuation checks the actual projection against the cursor.
(push)
(assert (= first-projection next-projection))
(assert (distinct first-projection next-projection))
(check-sat)
(pop)

; A cached page was checked against the cursor that populated its key.
; A key match authorizes reuse only for that same projection fingerprint.
(assert (= cached-cursor cached-projection))
(assert (= cached-cursor first-projection))
(assert (distinct cached-projection first-projection))
(check-sat)
