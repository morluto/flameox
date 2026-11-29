; One iteration of EvidenceRepository.query over a sorted, fixed inventory.
; rank counts all matches strictly before the next unread index.
(set-logic QF_LIA)
(declare-const page-start Int)
(declare-const index Int)
(declare-const start-rank Int)
(declare-const rank Int)
(declare-const emitted Int)
(declare-const capacity Int)
(declare-const matches Bool)
(assert (and (<= 0 page-start) (<= page-start index)
             (<= 1 capacity) (<= capacity 200)))
(define-fun invariant ((i Int) (r Int) (n Int)) Bool
  (and (<= 0 n) (<= n capacity) (= n (- r start-rank))
       (<= n (- i page-start))))
; Base case, before the first row of any page.
(push)
(assert (not (invariant page-start start-rank 0)))
(check-sat)
(pop)
; At capacity a matching row is retained as the first unread row for the
; continuation. Nonmatches may be consumed even after the page fills.
(assert (invariant index rank emitted))
(define-fun stop () Bool (and matches (= emitted capacity)))
(define-fun take () Bool (and matches (not stop)))
(define-fun next-index () Int (ite stop index (+ index 1)))
(define-fun next-rank () Int (ite take (+ rank 1) rank))
(define-fun next-emitted () Int (ite take (+ emitted 1) emitted))
(assert (or (not (invariant next-index next-rank next-emitted))
            (and stop (<= next-index page-start))
            (and stop (distinct next-index index))
            (and (not stop) (<= next-index index))))
(check-sat)
