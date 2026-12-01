(set-logic QF_UFDT)

(declare-sort Fingerprint 0)
(declare-sort PageAddress 0)
(declare-datatypes ((Result 0)) (((reject) (page (projection Fingerprint)))))
(declare-const cursor Fingerprint)
(declare-const current-projection Fingerprint)
(declare-const earlier-cursor Fingerprint)
(declare-const earlier-projection Fingerprint)
(declare-const requested-address PageAddress)
(declare-const stored-address PageAddress)

; The address binds request, source and offset. The optional second
; component binds the cursor population. Fingerprints abstract digests.
(define-fun cache-hit ((bind-population Bool)) Bool
  (and (= requested-address stored-address)
       (or (not bind-population) (= cursor earlier-cursor))))

(define-fun cold-page ((verify Bool) (expected Fingerprint) (observed Fingerprint)) Result
  (ite (or (not verify) (= expected observed)) (page observed) reject))

; Only accepted pages enter the cache. This may be a different cursor
; using the same request and offset after a new conversion.
(define-fun cached () Result (cold-page true earlier-cursor earlier-projection))
(define-fun serve ((reuse Bool) (verify Bool) (bind-population Bool)) Result
  (ite (and reuse ((_ is page) cached) (cache-hit bind-population))
       cached
       (cold-page verify cursor current-projection)))
(define-fun mixes-pages ((result Result)) Bool
  (and ((_ is page) result) (distinct (projection result) cursor)))

; The old cold path could accept a distinct projection.
(push)
(assert (mixes-pages (serve false false false)))
(check-sat)
(pop)

; A cold projection check alone still permits an unsafe warm hit.
(push)
(assert (mixes-pages (serve true true false)))
(check-sat)
(pop)

; Verify every newly decoded page.
(push)
(assert (mixes-pages (serve false true true)))
(check-sat)
(pop)

; Verify at insertion and bind lookup to the same cursor population.
(push)
(assert (mixes-pages (serve true true true)))
(check-sat)
(pop)

; The protected path can still serve an eligible cached page even when
; a hypothetical fresh decode would return a different projection.
(assert (= requested-address stored-address))
(assert (= cursor earlier-cursor))
(assert (distinct cursor current-projection))
(assert (= (serve true true true) (page cursor)))
(check-sat)
