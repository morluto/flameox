(set-logic QF_UFDT)

(declare-sort Directory 0)
(declare-datatypes ((Source 0)) (((skipped) (present (owner Directory)))))
(declare-const admitted Directory)
(declare-const queued-target Directory)
(declare-const pathname-target Directory)
(declare-const nofollow-open-succeeded Bool)
(declare-const retained-descriptor Directory)

; A queued directory must pass the native identity check before it
; can supply entries. The pathname can change again after admission.
(assert (=> nofollow-open-succeeded (= queued-target retained-descriptor)))
(assert (= admitted queued-target))
(define-fun pathname-sample () Source (present pathname-target))
(define-fun descriptor-sample () Source
  (ite nofollow-open-succeeded (present retained-descriptor) skipped))
(define-fun foreign ((sample Source)) Bool
  (and ((_ is present) sample) (distinct (owner sample) admitted)))

(push)
(assert (foreign pathname-sample))
(check-sat)
(pop)

(push)
(assert (foreign descriptor-sample))
(check-sat)
(pop)

; The safe sample still retains original metadata after a path swap.
(push)
(assert nofollow-open-succeeded)
(assert (distinct admitted pathname-target))
(assert (= descriptor-sample (present admitted)))
(check-sat)
(pop)
