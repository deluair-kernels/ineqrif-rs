//! `ineqrif-core` — SOTA Rust + ARM64/NEON distributional, decomposition, RIF/HDFE,
//! intergenerational mobility, optimal binscatter, and spatial segregation library.

pub mod binscatter;
pub mod hdfe;
pub mod inequality;
pub mod linalg;
pub mod mobility;
pub mod oaxaca;
pub mod rif;
pub mod rng;
pub mod segregation;
pub mod simd;
pub mod sort;

pub use binscatter::{BinEstimate, BinscatterConfig, BinscatterResult, PartitionScheme, binscatter};
pub use hdfe::HdfeProjector;
pub use inequality::{
    AtkinsonDecomposition, GeDecomposition, InequalityReport, ParetoTail,
    atkinson_subgroup_decomposition, ge_subgroup_decomposition, inequality_summary,
    weighted_atkinson, weighted_ge, weighted_gini,
};
pub use linalg::{ColMatrix, VcovType, WlsResult, weighted_logit_fit, wls_fit};
pub use mobility::{
    MobilityReport, RegionalMobilityEntry, intergenerational_mobility, regional_mobility,
};
pub use oaxaca::{
    CategoricalGroup, DecompTerm, OaxacaConfig, OaxacaDetailTerm, OaxacaReference, OaxacaResult,
    oaxaca_blinder,
};
pub use rif::{
    DensityKernel, DflOaxacaRifResult, RifRegressionResult, RifStat, RifVector, compute_rif,
    dfl_oaxaca_rif, rif_hd_regression,
};
pub use segregation::{
    HierarchicalTheilDecomp, SegregationReport, duncan_dissimilarity,
    hierarchical_theil_decomposition, segregation_summary,
};
pub use simd::has_neon_asm;
