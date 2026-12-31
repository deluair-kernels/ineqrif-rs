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
    AtkinsonDecomposition, GeDecomposition, InequalityReport, ParetoTail, RedistributionReport,
    atkinson_subgroup_decomposition, ge_subgroup_decomposition, ge01_subgroup_decompositions,
    inequality_summary, kakwani_reynolds_smolensky, weighted_atkinson, weighted_ge, weighted_gini,
    weighted_sgini,
};
pub use linalg::{
    ColMatrix, VcovType, WlsResult, symmetric_pivoted_pinv, weighted_logit_fit, wls_fit,
};
pub use mobility::{
    MobilityReport, RankBinPoint, RegionalMobilityEntry, conditional_mobility,
    intergenerational_mobility, rank_rank_curve, regional_mobility,
};
pub use oaxaca::{
    CategoricalGroup, DecompTerm, OaxacaConfig, OaxacaDetailTerm, OaxacaReference, OaxacaResult,
    OaxacaVcov, oaxaca_blinder,
};
pub use rif::{
    DensityKernel, DflOaxacaRifResult, RifRegressionResult, RifStat, RifVector, compute_rif,
    dfl_oaxaca_rif, rif_hd_regression, rif_hd_regression_multi, rif_hd_regression_with_options,
};
pub use segregation::{
    CarringtonTroskeResult, HierarchicalTheilDecomp, SegregationReport, carrington_troske_duncan,
    duncan_dissimilarity, hierarchical_theil_decomposition, segregation_summary,
};
pub use simd::has_neon_asm;
