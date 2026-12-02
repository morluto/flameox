; open_verified_outputs charges each returned byte once. A read returns at most
; its requested count and an empty read terminates the loop.
(set-logic QF_LIA)
(declare-const declared Int)
(declare-const remaining Int)
(declare-const hashed Int)
(declare-const read-bytes Int)
(declare-const probe-bytes Int)
(define-fun accounting ((left Int) (fed Int)) Bool
  (and (>= left 0) (>= fed 0) (= (+ left fed) declared)))
(assert (>= declared 0))

; The declared budget is intact before the first read.
(push)
(assert (not (accounting declared 0)))
(check-sat)
(pop)

; Any nonempty read preserves the invariant and consumes budget.
(assert (accounting remaining hashed))
(push)
(assert (and (> read-bytes 0) (<= read-bytes remaining)))
(assert (or (not (accounting (- remaining read-bytes) (+ hashed read-bytes)))
            (>= (- remaining read-bytes) remaining)))
(check-sat)
(pop)

; The length guard only permits digest comparison at the declared length and EOF.
(push)
(assert (and (= remaining 0) (= probe-bytes 0)))
(assert (or (distinct hashed declared) (> probe-bytes 0)))
(check-sat)
(pop)

; The loop and optional one-byte EOF probe admit at most one excess read byte.
(push)
(assert (and (>= probe-bytes 0) (<= probe-bytes 1)))
(assert (> (+ hashed probe-bytes) (+ declared 1)))
(check-sat)
(pop)

; Each accepted buffer receives exactly the digest input. Admitted declarations bound the
; sum of the earlier buffers, this file, and every remaining file.
(declare-const prior Int)
(declare-const later-declarations Int)
(declare-const budget Int)
(assert (and (>= prior 0) (>= later-declarations 0)
             (<= (+ prior declared later-declarations) budget)))
(push)
(assert (> (+ prior hashed) budget))
(check-sat)
(pop)

; The AIPerf writer starts with an empty projection and a positive budget.
(declare-const projection-budget Int)
(declare-const written Int)
(declare-const encoded-row Int)
(define-fun append-size () Int (+ written encoded-row))
(define-fun after-write () Int
  (ite (<= append-size projection-budget) append-size written))
(assert (> projection-budget 0))

(push)
(assert (> 0 projection-budget))
(check-sat)
(pop)

; A positive UTF-8 row may be appended only within the admitted total.
(push)
(assert (and (>= written 0) (<= written projection-budget) (> encoded-row 0)))
(assert (> after-write projection-budget))
(check-sat)
(pop)

; Memray carries one budget across its tables. The staged writer accepts a
; chunk only if the table stays within the budget remaining at its start.
(declare-const worker-budget Int)
(declare-const published Int)
(declare-const staged Int)
(declare-const chunk-size Int)
(define-fun remaining-for-table () Int (- worker-budget published))
(define-fun attempted-table () Int (+ staged chunk-size))
(define-fun fits-table () Bool (<= attempted-table remaining-for-table))
(define-fun accepted-table () Int (ite fits-table attempted-table staged))
(assert (and (>= published 0) (>= staged 0) (>= chunk-size 0)
             (<= staged remaining-for-table)))

; A writer that checks the budget after publication can exceed it.
(push)
(assert (> (+ published attempted-table) worker-budget))
(check-sat)
(pop)

; The guarded write keeps published and staged bytes within the budget.
(push)
(assert (> (+ published accepted-table) worker-budget))
(check-sat)
(pop)

; Charging a completed table leaves a valid budget for the next table.
(push)
(assert (< (- remaining-for-table accepted-table) 0))
(check-sat)
(pop)
