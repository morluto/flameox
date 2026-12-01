(set-logic ALL)
(declare-datatype Outcome ((success) (repository-corruption) (io-failure)))
; The authoritative check completed and established either validity or damage.
(declare-const saved-bundle-verified Bool)
(declare-const scratch-copy-verified Bool)

(define-fun old-outcome () Outcome
  (ite (and saved-bundle-verified scratch-copy-verified) success repository-corruption))
(define-fun outcome () Outcome
  (ite saved-bundle-verified (ite scratch-copy-verified success io-failure) repository-corruption))

(push)
(assert saved-bundle-verified)
(assert (not scratch-copy-verified))
(assert (= old-outcome repository-corruption))
(check-sat)
(pop)

(push)
(assert saved-bundle-verified)
(assert (not scratch-copy-verified))
(assert (distinct outcome io-failure))
(check-sat)
(pop)

(push)
(assert (not saved-bundle-verified))
(assert (distinct outcome repository-corruption))
(check-sat)
(pop)
