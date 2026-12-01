(set-logic QF_UFDT)

(declare-sort Document 0)
(declare-datatypes ((File 0)) (((absent) (present (contents Document)))))
(declare-const planned File)
(declare-const checked File)
(declare-const at-publication File)
(declare-const replacement Document)

; Model the two filesystem operations separately from the preflight check.
; Replacement installs the staged file. Exclusive creation leaves an existing
; destination untouched. Neither primitive compares the existing contents.
(define-fun publish ((exclusive Bool)) File
  (ite (and (= checked planned)
            (or (not exclusive) ((_ is absent) at-publication)))
       (present replacement)
       at-publication))

(define-fun competes-with-create () Bool
  (and (= planned absent) (= checked planned)
       ((_ is present) at-publication)
       (distinct at-publication (present replacement))))

; A file appears after the check. An ordinary replacement can clobber it.
(push)
(assert competes-with-create)
(assert (distinct (publish false) at-publication))
(check-sat)
(pop)

; An edit already visible at the post-staging check invalidates publication.
(push)
(assert ((_ is present) planned))
(assert ((_ is present) checked))
(assert (= checked at-publication))
(assert (distinct planned checked))
(assert (distinct (publish false) at-publication))
(check-sat)
(pop)

(push)
(assert competes-with-create)
(assert (distinct (publish true) at-publication))
(check-sat)
(pop)

(push)
(assert (= planned checked at-publication absent))
(assert (distinct (publish true) (present replacement)))
(check-sat)
(pop)

; For an existing file, the same preflight trace can precede an independent
; edit. The current replacement primitive still cannot distinguish that case.
(push)
(assert ((_ is present) planned))
(assert (= checked planned))
(assert ((_ is present) at-publication))
(assert (distinct planned at-publication (present replacement)))
(assert (distinct (publish false) at-publication))
(check-sat)
(pop)
