(set-logic ALL)
(declare-datatype Workspace ((unallocated) (request-owned) (released) (retained)))
(declare-datatype Outcome ((io-failure) (decode-failure) (invalid-input) (settled)))
(declare-const allocated Bool)
(declare-const export-read-failed Bool)
(declare-const verified Bool)
(declare-const cached Bool)
(assert (=> cached verified))
(assert (=> export-read-failed (and allocated (not verified))))

(define-fun begin () Workspace (ite allocated request-owned unallocated))
(define-fun end () Workspace
  (ite (= begin request-owned) (ite cached retained released) unallocated))
(define-fun previous () Outcome
  (ite allocated (ite export-read-failed invalid-input settled) decode-failure))
(define-fun outcome () Outcome
  (ite (or (not allocated) export-read-failed) io-failure settled))

(push)
(assert (not allocated))
(assert (= previous decode-failure))
(check-sat)
(pop)

(push)
(assert (not allocated))
(assert (or (distinct outcome io-failure) (distinct end unallocated)))
(check-sat)
(pop)

(push)
(assert (= end retained))
(assert (not (and allocated verified cached)))
(check-sat)
(pop)

(push)
(assert (and allocated (not cached)))
(assert (distinct end released))
(check-sat)
(pop)


; An exporter can write a directory that later cannot be read.
(push)
(assert export-read-failed)
(assert (= previous invalid-input))
(check-sat)
(pop)

; A failed export read leaves no retained output and reports storage failure.
(push)
(assert export-read-failed)
(assert (or (distinct end released) (distinct outcome io-failure)))
(check-sat)
(pop)
