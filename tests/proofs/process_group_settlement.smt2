(set-logic QF_UFDT)
(declare-datatypes ((Root 0)) (((already-exited) (exited-during-grace) (grace-expired))))
(declare-datatypes ((Group 0)) (((empty) (live) (signal-pending))))
(declare-const root Root)
(declare-const group Group)
(declare-const signal-settled Bool)
(declare-const sampled-descendants-stopped Bool)

(define-fun kill-dispatched ((always-settle Bool)) Bool
  (or always-settle ((_ is already-exited) root) ((_ is grace-expired) root)))
(define-fun group-after-dispatch ((always-settle Bool)) Group
  (ite (and (kill-dispatched always-settle) (= group live))
       (ite signal-settled empty signal-pending)
       group))
(define-fun receipt ((always-settle Bool) (confirm Bool)) Bool
  (and sampled-descendants-stopped
       (or (not confirm) (= (group-after-dispatch always-settle) empty))))

; The old early return can complete cleanup without sending SIGKILL.
(push)
(assert (= root exited-during-grace))
(assert (= group live))
(assert (receipt false false))
(assert (= (group-after-dispatch false) live))
(check-sat)
(pop)

; Dispatch still permits live processes while a signal is pending.
(push)
(assert (receipt true false))
(assert (= (group-after-dispatch true) signal-pending))
(check-sat)
(pop)

; The group check covers graceful and forced shutdown, even with pending signals.
(push)
(assert (receipt true true))
(assert (distinct (group-after-dispatch true) empty))
(check-sat)
(pop)

(declare-const group-exists Bool)
(declare-const enumeration-complete Bool)
(declare-const found-members Bool)
(declare-const found-live-member Bool)
(declare-const actual-live-member Bool)
(assert (=> actual-live-member group-exists))
(assert (=> found-live-member (and found-members actual-live-member)))
(assert (=> (and enumeration-complete found-members actual-live-member) found-live-member))
(define-fun old-observation () Bool (not found-live-member))
(define-fun settled-observation () Bool
  (or (not group-exists) (and enumeration-complete found-members (not found-live-member))))

; A probe reports a group still exists, while enumeration misses its live member.
(push)
(assert actual-live-member)
(assert old-observation)
(check-sat)
(pop)

(push)
(assert actual-live-member)
(assert settled-observation)
(check-sat)
(pop)
