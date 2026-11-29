; A scan counts the whole writable root. Other session commitments stay fixed for this sample.
(set-logic QF_LIA)
(declare-const initial Int)
(declare-const final Int)
(declare-const outside Int)
(declare-const peer-files Int)
(declare-const peer-reservation Int)
(declare-const headroom Int)
(declare-const ceiling Int)
(assert (and (>= initial 0) (>= final 0) (>= outside 0) (>= peer-files 0)
             (>= peer-reservation 0) (>= headroom 0) (>= ceiling 0)))

; Outside excludes the peer's directory. Its measured files consume its reservation.
(define-fun peer () Int (ite (> peer-files peer-reservation) peer-files peer-reservation))
(define-fun committed () Int (+ initial outside peer))
(define-fun remaining () Int (- ceiling committed headroom))
(define-fun scan-limit () Int (+ initial remaining))

; When the broker admits a positive scan limit, the sampled root fits iff the session fits.
(assert (>= remaining 0))
(assert (> scan-limit 0))
(assert (distinct (<= final scan-limit) (<= (+ final outside peer headroom) ceiling)))
(check-sat)
