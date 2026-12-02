; A directory symlink points n levels below the physical destination parent.
; The OS must first accept the spelling as traversable. Each following dot-dot
; traverses one real directory in this model.
(set-logic QF_LIA)
(declare-const physical_parent Int)
(declare-const lexical_parent Int)
(declare-const unwind Int)
(declare-const native_traversable Bool)
(assert (and (>= physical_parent 0) (>= lexical_parent 0) (> unwind 0)))
(define-fun filesystem_depth () Int (+ physical_parent unwind))
(define-fun lexical_depth () Int (+ lexical_parent 1))
(define-fun folded () Int
  (ite (< lexical_depth unwind) 0 (- lexical_depth unwind)))

; Lexical folding can publish under a different parent after an alias.
(push 1)
(assert (and native_traversable (not (= folded physical_parent))))
(check-sat)
(pop 1)

; Lexical folding can find an existing parent through an untraversable prefix.
(push 1)
(assert (and (not native_traversable) (= folded lexical_parent)))
(check-sat)
(pop 1)

; Establish the unwind invariant just after following the directory symlink.
(declare-const remaining Int)
(declare-const depth Int)
(push 1)
(assert (= remaining unwind))
(assert (= depth filesystem_depth))
(assert (not (= depth (+ physical_parent remaining))))
(check-sat)
(pop 1)

; Traversing one real parent consumes one step while preserving the target.
(push 1)
(assert (> remaining 0))
(assert (= depth (+ physical_parent remaining)))
(assert (not (= (- depth 1) (+ physical_parent (- remaining 1)))))
(check-sat)
(pop 1)

; Native admission and completed unwind are required to select the parent.
(define-fun selected () Bool (and native_traversable (= remaining 0)))
(push 1)
(assert (= depth (+ physical_parent remaining)))
(assert (and selected (or (not native_traversable) (not (= depth physical_parent)))))
(check-sat)
(pop 1)
