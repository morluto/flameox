(set-logic ALL)
(declare-datatype State ((staging) (awaiting-sync) (verified)))
(declare-const renamed Bool)
(declare-const bundle-matches Bool)
(declare-const synced Bool)
(declare-const input-available Bool)

(define-fun publication () State (ite renamed awaiting-sync staging))
(define-fun retry ((saved State)) State
  (ite (and (= saved awaiting-sync) bundle-matches synced) verified saved))
(define-fun old-recorded () Bool (and renamed synced bundle-matches))
(define-fun recorded () Bool (distinct publication staging))

; The old runtime lost ownership of a renamed bundle when the sync failed.
(push)
(assert (and renamed bundle-matches (not synced) (not input-available) (not old-recorded)))
(check-sat)
(pop)

(push)
(assert (and renamed (not recorded)))
(check-sat)
(pop)

(push)
(assert (= (retry publication) verified))
(assert (or (not renamed) (not bundle-matches) (not synced)))
(check-sat)
(pop)

; A retry depends on the recorded output, even after the input is gone.
(push)
(assert (and renamed bundle-matches synced (not input-available)))
(assert (distinct (retry publication) verified))
(check-sat)
(pop)
