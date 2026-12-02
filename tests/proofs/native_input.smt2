(set-logic QF_LIA)
; Remaining -1 represents the verified state. Nonnegative values are the unread byte budget.
(declare-const size Int)
(declare-const remaining Int)
(declare-const consumed Int)
(declare-const count Int)
(declare-const digest-matches Bool)
(declare-const end-of-file Bool)

(define-fun state-valid ((left Int) (read Int)) Bool
  (and (>= read 0)
       (or (and (>= left 0) (= (+ read left) size))
           (and (= left (- 1)) (= read size)))))
(define-fun next-remaining () Int
  (ite (> remaining 0) (- remaining count)
    (ite (and (= remaining 0) digest-matches end-of-file) (- 1) remaining)))
(define-fun next-consumed () Int
  (ite (> remaining 0) (+ consumed count) consumed))

(assert (>= size 0))

(push)
(assert (not (state-valid size 0)))
(check-sat)
(pop)

; A descriptor read supplies at most the requested byte count.
(assert (state-valid remaining consumed))
(assert (=> (> remaining 0) (and (> count 0) (<= count remaining))))
(push)
(assert (not (state-valid next-remaining next-consumed)))
(check-sat)
(pop)

(push)
; Entering verification requires all admitted bytes, an EOF probe, and the expected digest.
(assert (>= remaining 0))
(assert (= next-remaining (- 1)))
(assert (or (not end-of-file) (not digest-matches) (not (= next-consumed size))))
(check-sat)
(pop)

(push)
; Reads after verification consume no additional native bytes.
(assert (= remaining (- 1)))
(assert (or (distinct next-remaining remaining) (distinct next-consumed consumed)))
(check-sat)
(pop)

; The I/O failure transition is independent of the byte budget. A reader can
; retry a different request, but it cannot reopen the current failed stream.
(declare-const unreadable Bool)
(declare-const io-failure Bool)
(declare-const descriptor-succeeded Bool)
(define-fun unreadable-after () Bool (or unreadable io-failure))
(define-fun yields-data () Bool
  (and (not unreadable-after) descriptor-succeeded))

(push)
; Retrying a recovered descriptor was possible with no terminal I/O state.
(assert (and unreadable (not io-failure) descriptor-succeeded))
(check-sat)
(pop)

(push)
(assert (and (or unreadable io-failure) yields-data))
(check-sat)
(pop)

(push)
(assert (and unreadable (not unreadable-after)))
(check-sat)
(pop)
