(set-logic QF_UFDT)

(declare-sort Component 0)
(declare-const emptyPath Component)
(declare-datatypes ((SearchPath 0))
  (((omitted) (forwarded (pathValue Component)))))
(declare-datatypes ((Decoder 0))
  (((bind (tool Component) (executableBytes Component) (argvPath Component)
          (canonicalTarget Component) (searchPath SearchPath)))))
(declare-datatypes ((Invocation 0))
  (((invoke (decoder Decoder) (workingDirectory Component)))))
(declare-const admitted Invocation)
(declare-const later Invocation)

; Byte-only provenance allowed a second lookup to execute a different decoder.
(push)
(assert (distinct (executableBytes (decoder admitted)) (executableBytes (decoder later))))
(check-sat)
(pop)

; The old conversion key could alias distinct installations with identical bytes.
(push)
(assert (= (tool (decoder admitted)) (tool (decoder later))))
(assert (= (executableBytes (decoder admitted)) (executableBytes (decoder later))))
(assert (= (workingDirectory admitted) (workingDirectory later)))
(assert (distinct (canonicalTarget (decoder admitted)) (canonicalTarget (decoder later))))
(check-sat)
(pop)

; Conversion reuse binds the complete context. The decoder digest is modeled
; as a collision-free name for the executable and forwarded PATH.
(push)
(assert (= (decoder admitted) (decoder later)))
(assert (= (workingDirectory admitted) (workingDirectory later)))
(assert (distinct admitted later))
(check-sat)
(pop)

; Admission fixes the execution object even if ambient resolution changes.
(declare-const executed Invocation)
(assert (= executed admitted))
(push)
(assert (distinct later admitted))
(assert (distinct executed admitted))
(check-sat)
(pop)

; An unset PATH is distinct from an explicitly empty PATH.
(push)
(assert (= (searchPath (decoder admitted)) omitted))
(assert (= (searchPath (decoder later)) (forwarded emptyPath)))
(assert (= (decoder admitted) (decoder later)))
(check-sat)
(pop)

; A token that binds the same decoder can follow bytes into a new storage cwd.
(assert (= (decoder admitted) (decoder later)))
(assert (distinct (workingDirectory admitted) (workingDirectory later)))
(check-sat)
