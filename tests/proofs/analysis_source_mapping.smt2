(set-logic QF_LIA)
(declare-const layout_size Int)
(declare-const first_index Int)
(declare-const second_index Int)
(declare-const first_metadata_matches Bool)
(declare-const second_metadata_matches Bool)

(define-fun in_layout ((index Int)) Bool (and (<= 0 index) (< index layout_size)))
(define-fun old_mapping () Bool
  (and (in_layout first_index) (in_layout second_index)
       first_metadata_matches second_metadata_matches))
(define-fun valid_mapping () Bool (and old_mapping (distinct first_index second_index)))

; Equal content can satisfy both identity checks while one position is used twice.
(push)
(assert (and (= layout_size 2) old_mapping (= first_index second_index)))
(check-sat)
(pop)

(push)
(assert (and valid_mapping (= first_index second_index)))
(check-sat)
(pop)

; Distinct positions remain valid when the byte identities happen to match.
(push)
(assert (and (= layout_size 2) (= first_index 0) (= second_index 1)
             first_metadata_matches second_metadata_matches (not valid_mapping)))
(check-sat)
(pop)
