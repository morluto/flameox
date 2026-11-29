; Each query searches for a counterexample over arbitrary mathematical integers.
(set-logic QF_LIA)
(define-fun smaller ((a Int) (b Int)) Int (ite (< a b) a b))
(define-fun positive-part ((a Int)) Int (ite (> a 0) a 0))

; Shifting the origin of a paired wall-time measurement preserves the signed difference.
(declare-const baseline Int)
(declare-const candidate Int)
(declare-const origin Int)
(push 1)
(assert (distinct (- candidate baseline) (- (+ candidate origin) (+ baseline origin))))
(check-sat)
(pop 1)

; A diagnostic prefix with prior length min(seen, limit) grows by exactly the retained chunk.
(declare-const seen Int)
(declare-const limit Int)
(declare-const chunk Int)
(assert (>= seen 0))
(assert (>= limit 0))
(assert (>= chunk 0))
(define-fun retained-chunk () Int (smaller chunk (positive-part (- limit seen))))
(push 1)
(assert (distinct (+ (smaller seen limit) retained-chunk) (smaller (+ seen chunk) limit)))
(check-sat)
(pop 1)

; For any prior observation, splitting the next bytes across streams preserves the retained total.
; The first chunk that cannot be retained in full takes the observed total above the limit.
(declare-const second Int)
(assert (>= second 0))
(define-fun next-seen () Int (+ seen chunk))
(define-fun second-take () Int (smaller second (positive-part (- limit next-seen))))
(push 1)
(assert (or (distinct (+ retained-chunk second-take)
                      (smaller (+ chunk second) (positive-part (- limit seen))))
            (and (<= seen limit) (distinct (< retained-chunk chunk) (> next-seen limit)))))
(check-sat)
(pop 1)

; During setup, support bytes are written before the provider consumes its output budget.
; After setup, only provider output above its budget may increase the scratch commitment.
(declare-const support-size Int)
(declare-const support-written Int)
(declare-const output-limit Int)
(declare-const output-written Int)
(assert (and (>= support-size 0) (>= support-written 0) (<= support-written support-size)
             (>= output-limit 0) (>= output-written 0)))
(assert (=> (> output-written 0) (= support-written support-size)))
(define-fun reserved () Int (+ support-size output-limit))
(define-fun allocated () Int (+ support-written output-written))
(define-fun committed () Int (+ allocated (positive-part (- reserved allocated))))
(push 1)
(assert (distinct committed (+ reserved (positive-part (- output-written output-limit)))))
(check-sat)
(pop 1)

; A UTF-8 diagnostic re-encodes intact scalar values at their original width.
; Each U+FFFD can represent one, two, or three retained bytes, including a literal U+FFFD.
; The empty prefix has encoded = retained = replacements = 0.
(declare-const encoded Int)
(declare-const retained Int)
(declare-const replacements Int)
(declare-const width Int)
(declare-const replacement Bool)
(define-fun possible-bytes ((e Int) (r Int) (n Int)) Bool
  (and (<= (- e (* 2 n)) r) (<= r e)))
(push 1)
(assert (possible-bytes encoded retained replacements))
(assert (and (<= 1 width) (<= width (ite replacement 3 4))))
(assert (not (possible-bytes (+ encoded (ite replacement 3 width))
                             (+ retained width)
                             (+ replacements (ite replacement 1 0)))))
(check-sat)
(pop 1)

; Two partitions of the same scaling coordinate may contain different counts of
; positive measurements. Only positive measurements at an eligible coordinate fit.
(declare-const eligible-axis Bool)
(declare-const native-a Int)
(declare-const native-b Int)
(declare-const positive-a Int)
(declare-const positive-b Int)
(define-fun omitted ((native Int) (positive Int)) Int
  (- native (ite eligible-axis positive 0)))
(push 1)
(assert (and (<= 0 positive-a native-a) (<= 0 positive-b native-b)))
(define-fun omitted-split () Int (+ (omitted native-a positive-a) (omitted native-b positive-b)))
(assert (or (< omitted-split 0)
            (> omitted-split (+ native-a native-b))
            (distinct omitted-split (omitted (+ native-a native-b) (+ positive-a positive-b)))))
(check-sat)
(pop 1)
