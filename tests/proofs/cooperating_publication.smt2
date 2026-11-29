(set-logic QF_LIA)

(declare-const left-check Int)
(declare-const left-publish Int)
(declare-const right-check Int)
(declare-const right-publish Int)
(declare-const same-directory Bool)
(assert (and (< left-check left-publish) (< right-check right-publish)))
(assert (distinct left-check left-publish right-check right-publish))

; Both plans were made from the original bytes. Each publication installs
; different bytes, so a competing commit before the recheck makes it fail.
(define-fun left-sees-plan () Bool
  (or (not same-directory) (< left-check right-publish)))
(define-fun right-sees-plan () Bool
  (or (not same-directory) (< right-check left-publish)))
(define-fun both-accept () Bool (and left-sees-plan right-sees-plan))
(define-fun serialized () Bool
  (=> same-directory (or (< left-publish right-check) (< right-publish left-check))))

(push)
(assert same-directory)
(assert both-accept)
(check-sat)
(pop)

(push)
(assert same-directory)
(assert serialized)
(assert both-accept)
(check-sat)
(pop)

; Distinct directories can keep independent publication windows.
(push)
(assert (not same-directory))
(assert serialized)
(assert both-accept)
(assert (< left-check right-check left-publish right-publish))
(check-sat)
(pop)
