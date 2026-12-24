//! Exact value-set semantics of the P-Code templates (`cloudchaymber.vsa`) and the forward
//! runs of table resolution (`cloudchaymber.vsa.resolve`) and the self-modification fixpoint
//! (`cloudchaymber.vsa.smc`), on byte and word value sets.

pub mod resolve;
pub mod set;
pub mod smc;
pub mod step;
