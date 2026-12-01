(set-logic ALL)
(declare-sort DeviceModel 0)
(declare-const inventory (Array Int DeviceModel))
(declare-const ordinal Int)
(declare-const distractor Int)
(declare-const baseline-model DeviceModel)
(declare-const candidate-model DeviceModel)
(declare-const distractor-model DeviceModel)
(assert (distinct ordinal distractor))

(define-fun baseline-inventory () (Array Int DeviceModel)
  (store (store inventory ordinal baseline-model) distractor distractor-model))
(define-fun candidate-inventory () (Array Int DeviceModel)
  (store (store inventory distractor distractor-model) ordinal candidate-model))
(define-fun selected-from-baseline () DeviceModel (select baseline-inventory ordinal))
(define-fun selected-from-candidate () DeviceModel (select candidate-inventory ordinal))
(define-fun compatible () Bool (= selected-from-baseline selected-from-candidate))

; With the same ordinal and all other dimensions held constant, the old identity pairs the rows.
(push)
(assert (distinct baseline-model candidate-model))
(check-sat)
(pop)

(push)
(assert (distinct baseline-model candidate-model))
(assert compatible)
(check-sat)
(pop)

; Reordering entries and varying unrelated metadata cannot change the selected model.
(push)
(assert (= baseline-model candidate-model))
(assert (not compatible))
(check-sat)
(pop)

(declare-const label-key String)
(declare-const already-present Bool)
(define-fun reserved-key () Bool
  (or (= label-key "device")
      (= label-key "device_model")
      (= label-key "type_config_index")
      (= label-key "axis_types")))
(define-fun old-label-component () Bool (not already-present))
(define-fun label-component () Bool (and old-label-component (not reserved-key)))

; Without device metadata, a legacy label previously supplied its own device model.
(push)
(assert (= label-key "device_model"))
(assert old-label-component)
(check-sat)
(pop)

(push)
(assert reserved-key)
(assert label-component)
(check-sat)
(pop)
